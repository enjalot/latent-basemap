"""Complete M1 source truth: exact ordered L2, complete ties, distance/ID summary."""
from pathlib import Path
import sys,time,traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_m4_truth_v1 import Rows,build
from .owner_r4_truth_v1 import bundle
from .owner_p1_profiles_v1 import unbundle
from .owner_m2_truth_v2 import identities
from .architecture_rank_v1 import validate_architecture_truth


def canonicalize(value,qi,ri,qf,rf):
    value=dict(value)
    for k in ('ids','weights','source_distances_squared','source_top15_mean_squared_distance'):value[k]=value[k].copy()
    for row in range(len(qi)):
        lo,hi=value['offsets'][row:row+2];ii=value['ids'][lo:hi].copy();dd=value['source_distances_squared'][lo:hi].copy();ww=value['weights'][lo:hi].copy();order=np.lexsort((ii,dd))
        value['ids'][lo:hi]=ii[order];value['source_distances_squared'][lo:hi]=dd[order];value['weights'][lo:hi]=ww[order];value['source_top15_mean_squared_distance'][row]=np.sum(dd[order]*ww[order],dtype=np.float64)/15
    value['source_mean_arithmetic']='NumPyFP64 sum(distance_squared*weight) in ascending(distance,stableID) order, divided by15.'
    return identities(value,qi,ri,qf,rf)


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);started=time.monotonic();guard=threadpool_limits(1);reference=None
    try:
        source=read(checked(spec['source_result']))['result'];panel=spec['panel'];qname,rname,count={'clean':('dev','reference_clean',4096),'fitted':('fitted_A','train_A_1000000',512),'support':('dev','train_A_1000000',4096)}[panel];qr=source['roles'][qname];rr=source['roles'][rname]
        def array(b):return np.load(checked(b),allow_pickle=False)
        qi=array(qr['ids']).astype(np.int64);qf=array(qr['families']).astype(np.int64);ri=array(rr['ids']).astype(np.int64);rf=array(rr['families']).astype(np.int64)
        if len(qi)!=count or len(ri)!=1000000:raise ValueError('M1 full prescribed roles required')
        reference=Rows(rr);pieces=[];bindings=[];begin=0;reuse=None
        if spec.get('reuse_truth'):
            cached=read(checked(spec['reuse_cache']))['result'];oldname='fitted_A' if panel=='fitted' else 'dev';oldrole=cached['roles'][oldname];old=unbundle(spec['reuse_truth']);n=len(old['cutoff']);oldqi=array(oldrole['ids'])[:n];oldqf=array(oldrole['families'])[:n]
            if not np.array_equal(qi[:n],oldqi) or not np.array_equal(qf[:n],oldqf):raise ValueError('Reused query prefix differs')
            if rr['canonical_parent']!=cached['canonical'][rname] or not np.array_equal(ri,array(cached['roles'][rname]['ids'])) or not np.array_equal(rf,array(cached['roles'][rname]['families'])):raise ValueError('Reused reference identity differs')
            actual=Rows(qr);oldvalues=array(cached['canonical'][oldname])[:n]
            try:
                if not np.array_equal(actual[np.arange(n)].view(np.uint32),oldvalues.view(np.uint32)):raise ValueError('Reused query canonical bytes differ')
            finally:actual.close()
            validate_architecture_truth(old,qi[:n],ri)
            if old['metric']!='squared_l2_on_guarded_canonical_fp32' or 'ordered' not in old['distance_arithmetic'] or old['scope']!='current_reference':raise ValueError('Reused source arithmetic differs')
            old=canonicalize(old,qi[:n],ri,qf[:n],rf);pieces.append(old);begin=n;reuse=dict(truth=spec['reuse_truth'],cache=spec['reuse_cache'],rows=n,scope='Authenticated complete source target IDs/distances/weights. Distance/ID summary recomputed; no candidate outcome selection.')
        for first in range(begin,count,256):
            last=min(first+256,count);dest=out/'retained'/f'truth-{first}-{last}.json'
            if dest.exists():piece=unbundle(bind(dest));validate_architecture_truth(piece,qi[first:last],ri)
            else:
                query=Rows(qr,np.arange(first,last))
                try:piece=build(query,reference,qi[first:last],ri,qf[first:last],rf,dict(scientific=spec['scientific'],source=spec['source_result'],panel=panel,query_slice=[first,last]))
                finally:query.close()
                piece=canonicalize(piece,qi[first:last],ri,qf[first:last],rf);write(dest,bundle(dest.with_suffix('.npz'),piece))
            pieces.append(piece);bindings.append(bind(dest));write(out/'progress.json',dict(completed_queries=last,required=count,reused_queries=begin,elapsed_seconds=time.monotonic()-started))
        truth=dict(pieces[-1]);offsets=[0]
        for p in pieces:offsets.extend((p['offsets'][1:]+offsets[-1]).tolist())
        truth['offsets']=np.asarray(offsets,np.int64)
        for k in ('ids','weights','source_distances_squared','eligible_counts','cutoff','strict_source_count','boundary_source_count','source_top15_mean_squared_distance'):truth[k]=np.concatenate([p[k] for p in pieces])
        truth.update(backend='m1-resumable-ordered-fp64-source-truth-v1',provenance=dict(scientific=spec['scientific'],source=spec['source_result'],panel=panel,pieces=bindings,reuse=reuse),timing=dict(elapsed_seconds=time.monotonic()-started),distance_pairs=sum(p['distance_pairs'] for p in pieces[(1 if reuse else 0):]))
        truth=identities(truth,qi,ri,qf,rf);dest=out/'retained/truth.json';write(dest,bundle(dest.with_suffix('.npz'),truth));subset=None
        if panel=='support':
            sub=dict(truth);end=int(truth['offsets'][512]);sub['offsets']=truth['offsets'][:513].copy()
            for k in ('ids','weights','source_distances_squared'):sub[k]=truth[k][:end].copy()
            for k in ('eligible_counts','cutoff','strict_source_count','boundary_source_count','source_top15_mean_squared_distance'):sub[k]=truth[k][:512].copy()
            sub['provenance']=dict(authenticated_parent=bind(dest),query_positions=[0,512],scope='First512 dev versus originaltraining1M, own complete truth identity.');sub=identities(sub,qi[:512],ri,qf[:512],rf);d=out/'retained/unseen-fitted-truth.json';write(d,bundle(d.with_suffix('.npz'),sub));subset=bind(d)
        write(out/'result.json',dict(status='complete',result=dict(truth=bind(dest),unseen_fitted_truth=subset,source=spec['source_result'],scientific=spec['scientific'],panel=panel,queries=count,references=len(ri),reuse=reuse,complete_entries=len(truth['ids']),scope='Complete originalM1 source truth and source-only cohorts, fullboundary ties; no fitted candidate outcomes.'),elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise
    finally:
        if reference is not None:reference.close()


if __name__=='__main__':main(sys.argv[1])
