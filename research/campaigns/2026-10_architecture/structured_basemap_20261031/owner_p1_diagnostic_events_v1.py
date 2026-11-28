"""Freeze the registered R1 own-code panel using source identities alone.

R4 already exposed the shared code elsewhere. This materialization makes no
selection from those outcomes: every choice is the original fixed R1 rule.
No code values or checkpoint tensors are opened by this producer.
"""
from pathlib import Path
import hashlib
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits, threadpool_info
from .durable_common import bind, checked, read, write
from .owner_r4_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle
from .architecture_rank_v1 import validate_architecture_truth
from experiments.benchmark_20261019.truth import array_sha256


def prepare(spec,out):
    scientific=read(checked(spec['scientific']));scoring=read(checked(spec['scoring']))
    if scientific['code_diagnostics']!=scoring['code_diagnostics']:
        raise ValueError('Different registered own-code diagnostic')
    cached=read(checked(spec['source_cache_result']))['result']
    truth_record=read(checked(spec['truth_result']))['result']
    truth=unbundle(truth_record['truth'])
    qi=np.load(checked(cached['roles']['dev']['ids']),allow_pickle=False)
    qf=np.load(checked(cached['roles']['dev']['families']),allow_pickle=False)
    ri=np.load(checked(cached['roles']['reference_clean']['ids']),allow_pickle=False)
    rf=np.load(checked(cached['roles']['reference_clean']['families']),allow_pickle=False)
    if len(qi)!=2048 or len(ri)!=1000000 or truth_record['panel']!='clean':
        raise ValueError('Exact first2048/full1M source truth required')
    validate_architecture_truth(truth,qi,ri,15)
    if truth['query_families_sha256']!=array_sha256(qf) or truth['reference_families_sha256']!=array_sha256(rf):
        raise ValueError('Truth family identity differs')
    if truth['provenance']['source_identity']!=scientific['p1_source_identity']:
        raise ValueError('Unmatched source graph/population identity')
    for key,role in (('query','dev'),('reference','reference_clean')):
        if truth['provenance']['canonical_'+key]!=cached['canonical'][role]:
            raise ValueError('Canonical source binding differs')
    order=np.argsort(ri,kind='stable');sorted_ids=ri[order]
    rng=np.random.Generator(np.random.PCG64(27310042))
    offsets=np.array(truth['offsets'][:513],copy=True)
    target_ids=np.array(truth['ids'][:offsets[-1]],copy=True)
    target_weights=np.array(truth['weights'][:offsets[-1]],copy=True)
    positions=np.searchsorted(sorted_ids,target_ids)
    if np.any(positions==len(ri)) or not np.array_equal(sorted_ids[positions],target_ids):
        raise ValueError('Source target is missing from reference')
    target_rows=order[positions]
    negative_rows=np.full((512,16),-1,np.int64)
    negative_ids=np.full((512,16),-1,np.int64)
    legal_counts=np.empty(512,np.int64);attempts=np.zeros(512,np.int64)
    unresolved=[]
    for q in range(512):
        targets=target_ids[offsets[q]:offsets[q+1]]
        weights=target_weights[offsets[q]:offsets[q+1]]
        if abs(float(weights.sum())-15)>1e-10:
            raise ValueError('Complete source target mass differs')
        legal=(ri!=qi[q])&(rf!=qf[q]);legal[target_rows[offsets[q]:offsets[q+1]]]=False
        legal_counts[q]=int(legal.sum())
        if not legal_counts[q]:
            unresolved.append(dict(query=int(qi[q]),reason='No legal negative; query remains in fixed panel'))
            continue
        for slot in range(16):
            while True:
                row=int(order[int(rng.integers(0,len(ri)))])
                attempts[q]+=1
                if legal[row]:break
            negative_rows[q,slot]=row;negative_ids[q,slot]=ri[row]
        if np.isin(negative_ids[q],targets).any() or np.any(rf[negative_rows[q]]==qf[q]) or np.any(negative_ids[q]==qi[q]):
            raise AssertionError('Fixed legal negative draw failed')
    value=dict(query_ids=qi[:512],query_families=qf[:512],target_offsets=offsets,
        target_ids=target_ids,target_rows=target_rows,target_membership_weights=target_weights,
        target_unit_weights=target_weights/15,negative_rows=negative_rows,negative_ids=negative_ids,
        legal_negative_counts=legal_counts,negative_draw_attempts=attempts,
        generator='NumPy PCG64 seed27310042; scalar uniform reference-index draws in sorted stable-ID order; query-major/slot-major rejection with replacement.',
        unresolved=unresolved,scientific=spec['scientific'],scoring=spec['scoring'],
        source_cache=spec['source_cache_result'],source_truth=truth_record['truth'],
        complete_truth_identity=truth['complete_truth_identity'],
        diagnostic=scoring['code_diagnostics'],
        exposure='Shared R4 code results were already exposed. These exact procedural choices were registered before those outcomes; this later source-only materialization reads no code values and provides no new confirmation.',
        scope='First512 fixed development queries and full tied source-top15 targets against exact clean1M reference; no source graph change or new optimization.')
    archive=bundle(out/'retained/events.npz',value);write(out/'retained/events.json',archive)
    return dict(events=bind(out/'retained/events.json'),queries=512,targets=len(target_ids),
        negative_occurrences=int(np.sum(negative_rows>=0)),unresolved=unresolved,source_only=True,
        next='Read the two bound code states only after this immutable event artifact exists.')


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic();guard=threadpool_limits(1)
    try:
        if any(p['num_threads']!=1 for p in threadpool_info()):raise RuntimeError('Single thread required')
        result=prepare(spec,out)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-begun,scientific_rejection=False));raise


if __name__=='__main__':main(sys.argv[1])
