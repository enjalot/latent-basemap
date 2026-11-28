"""Qualified static 2D/3D coordinate lookup; no source reranking or moving maps."""
from .common import *
from . import window_population_four_million as study
import numpy as np
from scipy.spatial import cKDTree
import scipy
import sys,time,resource

QUAL=ROOT/'reports/hierarchy-window-four-million-spatial-lookup-qualification-v1.json'


def squared(q,z):
    result=np.zeros(len(z),np.float64)
    for j in range(z.shape[1]):
        delta=z[:,j].astype(np.float64)-np.float64(q[j]);result+=delta*delta
    return result


class WindowIndex:
    """Stable-ID cutoff ties under the same explicit FP64 distance arithmetic."""
    def __init__(self,coordinates,ids,owners):
        self.z=np.asarray(coordinates,np.float64);self.ids=np.asarray(ids,np.int64);self.owner=np.asarray(owners)
        assert len(self.ids)==len(self.z)==len(self.owner) and np.isfinite(self.z).all()
        assert self.z.shape[1] in (2,3) and np.max(np.abs(self.z))<1e6
        self.windows={}
        for label in np.unique(self.owner):
            positions=np.flatnonzero(self.owner==label);z=np.ascontiguousarray(self.z[positions])
            tree=cKDTree(z,copy_data=True);tree.data.flags.writeable=False
            self.windows[int(label)]=(positions,tree,float(np.abs(z).max()))
        self.z.flags.writeable=False;self.ids.flags.writeable=False;self.owner.flags.writeable=False

    def lookup(self,queries,owners,k):
        q=np.asarray(queries,np.float64);owners=np.asarray(owners);out=np.empty((len(q),k),np.int64)
        assert q.shape[1]==self.z.shape[1] and np.isfinite(q).all() and np.max(np.abs(q))<1e6
        candidate_counts=np.empty(len(q),np.int64)
        for label in np.unique(owners):
            ix=np.flatnonzero(owners==label);positions,tree,maximum=self.windows[int(label)]
            assert len(positions)>=k
            _,initial=tree.query(q[ix],k=k,eps=0,workers=1)
            initial=np.asarray(initial).reshape(len(ix),k)
            for row,first in zip(ix,initial):
                cutoff=float(squared(q[row],self.z[positions[first]]).max())
                # Include all exact cutoff ties plus a conservative floating-point
                # boundary shell. Exact distances/IDs determine the final output.
                shell=64*np.finfo(np.float64).eps*(1+maximum+float(np.abs(q[row]).max()))
                candidates=np.asarray(tree.query_ball_point(q[row],np.sqrt(cutoff)+shell,eps=0,workers=1),np.int64)
                candidates=np.union1d(candidates,first);p=positions[candidates]
                order=np.lexsort((self.ids[p],squared(q[row],self.z[p])))[:k]
                out[row]=p[order];candidate_counts[row]=len(p)
        return out,candidate_counts


def dense(index,queries,owners,k):
    result=[]
    for q,label in zip(queries,owners):
        p=np.flatnonzero(index.owner==label)
        result.append(p[np.lexsort((index.ids[p],squared(q,index.z[p])))[:k]])
    return np.asarray(result,np.int64)


def qualify():
    start=time.monotonic();study.registry();rng=np.random.default_rng(2026103014);cases=[]
    for dim in (2,3):
        for kind in ('random','duplicates','all_tied','near_ulp'):
            z=rng.normal(size=(512,dim));q=rng.normal(size=(32,dim));owner=np.arange(512)%4;qo=np.arange(32)%4
            if kind=='duplicates':z[:128]=0;q[:16]=0
            if kind=='all_tied':z[:]=0;q[:]=0
            if kind=='near_ulp':
                z[:]=0;z[:,0]=1.;z[::2,0]=np.nextafter(1.,2.);z[::3,0]=np.nextafter(1.,0.);q[:]=0
            ids=rng.permutation(np.arange(512)*17+109);index=WindowIndex(z,ids,owner)
            for k in (1,15,64):
                got,counts=index.lookup(q,qo,k);expected=dense(index,q,qo,k);assert np.array_equal(got,expected)
                ix=np.r_[31:0:-1,0,7,7];reverse,_=index.lookup(q[ix],qo[ix],k);assert np.array_equal(reverse,got[ix])
                cases.append(dict(dimensions=dim,kind=kind,k=k,queries=len(q),full_dense_exact=True,reordered_duplicate_exact=True,
                    maximum_cutoff_candidates=int(counts.max())))
    immutable(QUAL,dict(status='passed',registration=bind(study.REG),cases=cases,scipy_version=scipy.__version__,numpy_version=np.__version__,
        contract='Static Euclidean coordinate nearest neighbors inside the assigned overview window. Exact explicit FP64 squared distances and stable-ID cutoff tie ordering. Query IDs are disjoint from indexed reference IDs; clicked-reference/self-exclusion is outside this benchmark.',
        limitations='A bounded numerical qualification, not a proof for arbitrary unbounded/nonfinite coordinates. Each real data cell additionally compares16calibration queries with a complete dense eligible-window oracle at all three budgets.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def run(ds):
    start=time.monotonic();r=study.registry();assert read(QUAL)['status']=='passed';out=study.directory(ds)
    pre=read(out/'prepare.json');roles=np.load(checked(pre['roles']));ri=np.asarray(roles['reference_ids'],np.int64)
    cal=np.arange(4096,5120);qi=roles['query_ids'][cal];assert not np.isin(qi,ri).any()
    rows=[];missing=[];load_records=[]
    for dim in r['dimensions'][ds]:
        path=out/f'projection-d{dim}.json'
        if not path.exists():missing.append(dict(dimensions=dim,reason='No valid terminal projection'));continue
        record=read(path);assert record['status']=='complete';tick=time.monotonic();binding=checked(record['arrays']);a=np.load(binding)
        qo=a['query_owner'][cal];ro=a['reference_owner'];load_s=time.monotonic()-tick
        load_records.append(dict(dimensions=dim,projection=bind(path),archive_open_and_owner_load_seconds=load_s,compressed_bytes=binding.stat().st_size))
        for model in study.models(dim):
            key=study.KEYS[model];tick=time.monotonic();qm=a['queries_'+key][cal];rm=a['reference_'+key];coordinate_load_s=time.monotonic()-tick
            for n in (study.SMALL,study.LARGE):
                tick=time.monotonic();index=WindowIndex(rm[:n],ri[:n],ro[:n]);build_s=time.monotonic()-tick
                witness=np.asarray([np.flatnonzero(qo==label)[0] for label in np.unique(qo)],np.int64)
                witness=np.r_[witness,np.setdiff1d(np.arange(len(qo)),witness)][:16]
                qualification=[]
                for k in (15,250,2000):
                    got,counts=index.lookup(qm[witness],qo[witness],k);expected=dense(index,qm[witness],qo[witness],k);assert np.array_equal(got,expected)
                    qualification.append(dict(k=k,full_dense_exact=True,queries=16,calibration_positions=witness.tolist(),owner_windows=qo[witness].tolist(),positions_sha256=study.atlas.sha_bytes(got)))
                observations=[]
                for k in (15,250,2000):
                    for batch in (1,32,256,1024):
                        expected=None
                        for repeat in range(3):
                            tick=time.monotonic();positions,counts=index.lookup(qm[:batch],qo[:batch],k);seconds=time.monotonic()-tick
                            if expected is None:expected=positions.copy()
                            else:assert np.array_equal(positions,expected)
                            observations.append(dict(k=k,batch=batch,repeat=repeat,seconds=seconds,queries_per_second=batch/seconds,
                                cutoff_candidates_mean=float(counts.mean()),cutoff_candidates_max=int(counts.max()),positions_sha256=study.atlas.sha_bytes(positions)))
                rows.append(dict(model=model,dimensions=dim,reference_rows=n,coordinate_load_seconds_shared_for_both_prefixes=coordinate_load_s,
                    index_build_seconds=build_s,real_calibration_dense_checks=qualification,observations=observations,
                    reference_owner_counts=np.bincount(ro[:n],minlength=16).tolist(),coordinate_bytes=int(rm[:n].nbytes),
                    index_float64_coordinate_bytes=int(index.z.nbytes),owner_partition_positions_bytes=n*8))
                write(out/'spatial-lookup-live.json',dict(status='running',completed_cells=len(rows),last_model=model,last_population=n,elapsed_seconds=time.monotonic()-start,updated_utc=now()))
                del index
        a.close()
    immutable(out/'spatial-lookup.json',dict(status='complete',registration=bind(study.REG),dataset=ds,qualification=bind(QUAL),cells=rows,unavailable=missing,
        scientific_status='partial' if missing else 'complete',load_records=load_records,scipy_version=scipy.__version__,numpy_version=np.__version__,
        process_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),elapsed_seconds=time.monotonic()-start,
        contract='Persistent assigned-window coordinate lookup. Exact map-space ordering with stable-ID ties; no high-dimensional retrieval/reranking, refitting, query-conditioned layouts or changing old coordinates.',
        timing_scope='Fresh process elapsed and archive/coordinate load/index construction separate from RAM-resident warm queries. Three ordered repetitions are shared-host observations, not independent experimental replication, latency percentiles or causal speedup. k includes returning all coordinate-neighbor positions. Source encoding/PCA/arrival insertion, network, rendering and clicked-point self-exclusion are outside this benchmark.',
        memory_scope='Process peak RSS includes imports/loaded arrays and cumulative maximum, not isolated index allocation. Reported coordinate/position bytes omit tree-node and Python overhead.',promotion='Not assessed',completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
