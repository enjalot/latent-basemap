"""Resumable exact M2 source truth with normalized integer identities.

The already completed 2048-query source truth can be reused after complete
identity joins; its exact target table is reordered to this producer's frozen
strict-first/stable-ID reduction order. No model outcome enters this reuse.
"""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_m4_truth_v1 import Rows,build
from .owner_r4_truth_v1 import bundle
from .owner_p1_profiles_v1 import unbundle
from .architecture_rank_v1 import truth_identity,validate_architecture_truth
from .architecture_truth_v1 import complete_truth_identity
from experiments.benchmark_20261019.truth import array_sha256


def identities(value,qi,ri,qf,rf):
    value.update(query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)),reference_ids_ordered_sha256=array_sha256(ri),query_families_sha256=array_sha256(qf),reference_families_sha256=array_sha256(rf))
    validate_architecture_truth(value,qi,ri,15)
    value['rank_truth_identity']=truth_identity(value);value['complete_truth_identity']=complete_truth_identity(value)
    return value


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic();guard=threadpool_limits(1);r=None
    try:
        source=read(checked(spec['source_result']))['result'];role=spec['query_role'];qr=source['roles'][role];rr=source['roles']['reference']
        def array(b):return np.load(checked(b),allow_pickle=False)
        rawqi=array(qr['ids']);rawri=array(rr['ids'])
        if max(int(rawqi.max()),int(rawri.max()))>np.iinfo(np.int64).max:raise ValueError('Stable IDs outside canonical int64 range')
        qi=rawqi.astype(np.int64);ri=rawri.astype(np.int64);qf=array(qr['families']).astype(np.int64);rf=array(rr['families']).astype(np.int64)
        if len(qi)!=(4096 if role=='query' else 1024) or len(ri)!=1000000:raise ValueError('Complete fixed M2 roles required')
        r=Rows(rr);pieces=[];piece_bindings=[];begin=0;reuse=None
        if role=='query' and spec.get('reuse_truth'):
            cached=read(checked(spec['reuse_cache']))['result'];old_role=cached['roles']['dev']
            if not np.array_equal(qi[:2048],array(old_role['ids'])) or not np.array_equal(qf[:2048],array(old_role['families'])):
                raise ValueError('Inherited source truth query prefix differs')
            if rr['canonical_parent']!=cached['canonical']['reference_clean'] or not np.array_equal(ri,array(cached['roles']['reference_clean']['ids'])) or not np.array_equal(rf,array(cached['roles']['reference_clean']['families'])):
                raise ValueError('Inherited full reference identity differs')
            actual=Rows(qr);old=np.load(checked(cached['canonical']['dev']),allow_pickle=False)
            try:
                if not np.array_equal(actual[np.arange(2048)].view(np.uint32),old.view(np.uint32)):raise ValueError('Inherited canonical query bytes differ')
            finally:actual.close()
            old=unbundle(spec['reuse_truth']);validate_architecture_truth(old,qi[:2048],ri)
            if old['metric']!='squared_l2_on_guarded_canonical_fp32' or 'ordered' not in old['distance_arithmetic'] or old['scope']!='current_reference':raise ValueError('Inherited truth arithmetic differs')
            old=dict(old)
            for k in ('ids','weights','source_distances_squared','source_top15_mean_squared_distance'):old[k]=old[k].copy()
            for row in range(2048):
                lo,hi=old['offsets'][row:row+2];ii=old['ids'][lo:hi].copy();dd=old['source_distances_squared'][lo:hi].copy();ww=old['weights'][lo:hi].copy();order=np.lexsort((ii,dd>=old['cutoff'][row]))
                old['ids'][lo:hi]=ii[order];old['source_distances_squared'][lo:hi]=dd[order];old['weights'][lo:hi]=ww[order];old['source_top15_mean_squared_distance'][row]=np.sum(dd[order]*ww[order],dtype=np.float64)/15
            old=identities(old,qi[:2048],ri,qf[:2048],rf);pieces.append(old);begin=2048;reuse=dict(truth=spec['reuse_truth'],cache=spec['reuse_cache'],rows=2048,scope='Exact existing target IDs/distances/weights; order and mean summary canonicalized to strict-first/stable-ID, without any source search or outcome selection.')
        for first in range(begin,len(qi),256):
            last=min(first+256,len(qi));dest=out/'retained'/f'truth-{first}-{last}.json'
            if dest.exists():
                piece=unbundle(bind(dest));validate_architecture_truth(piece,qi[first:last],ri)
            else:
                q=Rows(qr,np.arange(first,last))
                try:piece=build(q,r,qi[first:last],ri,qf[first:last],rf,dict(scientific=spec['scientific'],source=spec['source_result'],query_role=role,query_slice=[first,last],reference_role='clean1000000',identity_policy='Normalize lossless nonnegative stableIDs to int64 before hashing.'))
                finally:q.close()
                write(dest,bundle(dest.with_suffix('.npz'),piece))
            pieces.append(piece);piece_bindings.append(bind(dest));write(out/'progress.json',dict(completed_queries=last,required=len(qi),reused_queries=begin,elapsed_seconds=time.monotonic()-started))
        truth=dict(pieces[-1]);offsets=[0]
        for piece in pieces:offsets.extend((piece['offsets'][1:]+offsets[-1]).tolist())
        truth['offsets']=np.asarray(offsets,np.int64)
        for key in ('ids','weights','source_distances_squared','eligible_counts','cutoff','strict_source_count','boundary_source_count','source_top15_mean_squared_distance'):truth[key]=np.concatenate([p[key] for p in pieces])
        truth.update(backend='m2-resumable-ordered-fp64-source-truth-v2',provenance=dict(scientific=spec['scientific'],source=spec['source_result'],pieces=piece_bindings,reuse=reuse,query_role=role),source_mean_arithmetic='NumPyFP64 weighted sum in strict-first/boundary-second stableID order, divided by15.',distance_pairs=sum(p['distance_pairs'] for p in pieces[(1 if reuse else 0):]),timing=dict(elapsed_seconds=time.monotonic()-started),scope='current_reference')
        truth=identities(truth,qi,ri,qf,rf);dest=out/'retained/truth.json';write(dest,bundle(dest.with_suffix('.npz'),truth))
        write(out/'result.json',dict(status='complete',result=dict(truth=bind(dest),scientific=spec['scientific'],source=spec['source_result'],query_role=role,queries=len(qi),references=len(ri),reuse=reuse,timing=truth['timing'],complete_entries=len(truth['ids']),scope='Uniform exact source arithmetic, lossless normalizedint64 identity, protected roles closed. Intermediate256-query shards persisted; no fitted quality.'),elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise
    finally:
        if r is not None:r.close()


if __name__=='__main__':main(sys.argv[1])
