"""Exhaustive ordered-FP64 code ranks; qualify before any larger comparison."""
from .common import *
from .jobs import enqueue, spec
from experiments.benchmark_20261019 import metrics
from experiments.benchmark_20261019.truth import array_sha256
from numba import njit, prange, set_num_threads
import numpy as np
import sys
import time

REG=ROOT/'registrations/wide-code-rank-qualification-v1.json'
OUT=ROOT/'reports/wide-code-rank-qualification-v1.json'


@njit(cache=True,parallel=True)
def distances(queries,references):
    out=np.empty((len(queries),len(references)),np.float64)
    for q in prange(len(queries)):
        for i in range(len(references)):
            total=0.
            for d in range(queries.shape[1]):
                delta=references[i,d]-queries[q,d]
                total=total+delta*delta
            out[q,i]=total
    return out


def exact(qm,rm,qi,ri,truth,*,qualified=True,threads=2,batch=8):
    if qualified:
        q=read(OUT);assert q['status']=='complete' and q['qualification_passed'];checked(q['source']);checked(q['metric'])
    started=time.monotonic();qm=np.asarray(qm,np.float64);rm=np.asarray(rm,np.float64);qi=np.asarray(qi,np.int64);ri=np.asarray(ri,np.int64)
    assert np.isfinite(qm).all() and np.isfinite(rm).all();offsets,ids,_=metrics._validate_truth(truth,qi,ri)
    order=np.argsort(ri,kind='stable');where=np.searchsorted(ri[order],ids);pos=order[where];assert np.array_equal(ri[pos],ids)
    strict=np.zeros(len(ids),np.int64);ties=strict.copy();top=np.empty((len(qi),15),np.int64);topd=np.empty((len(qi),15),np.float64)
    set_num_threads(threads)
    for begin in range(0,len(qi),batch):
        ds=distances(qm[begin:begin+batch],rm)
        for j,d in enumerate(ds):
            row=begin+j;d[ri==qi[row]]=np.inf;lo,hi=offsets[row:row+2];target=d[pos[lo:hi]];sorted_d=np.sort(d)
            strict[lo:hi]=np.searchsorted(sorted_d,target,side='left');ties[lo:hi]=np.searchsorted(sorted_d,target,side='right')-strict[lo:hi]
            eligible=np.flatnonzero(d<=sorted_d[14]);selected=eligible[np.lexsort((ri[eligible],d[eligible]))[:15]]
            top[row]=selected;topd[row]=d[selected]
    assert np.all(ties>=1)
    return dict(rank_strictly_closer=strict,rank_tie_count=ties,map_top15_reference_positions=top,map_top15_distance_squared=topd,
        query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)),backend='CPU-exhaustive-ordered-FP64-code-rank-v1',
        distance_arithmetic='FP64 component subtraction and square; sequential sum in dimension order; fastmath disabled; full reference eligibility',
        tie_policy='exactFP64 equality; complete rank interval; top15 sorted by distance then stable ID',
        execution_seconds=time.monotonic()-started,threads=threads)


def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-P5-wide-rank-qualification-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),
        source=bind(__file__),metric=bind(metrics.__file__),
        purpose='Qualify exact exhaustive arithmetic for16/32/96D codes and measure synthetic full-reference runtime before larger comparison admission. No source quality outcomes.',
        checks='Compare scalar canonical metrics ranks/ties/top15, recall and actual budgets on self-exclusion, shuffled IDs, duplicate/collapsed/nextafter, small and large finite scales. Exact orderedFP64 distances; fastmath disabled. Every production score later requires6 scalar witnesses.',
        benchmark='Synthetic fixed seed2026102792;32 queries and1M references at each of16/32/96D. Warm compiler before timing. Extrapolate4096-query scoring and retain factor2 safety margin.',
        forecast=dict(cpu_wall_seconds=600,threads=2,host_gib=8,new_storage_gib=.01,gpu_stage_hours=0)))
    enqueue(spec('wide-code-rank-qualification-v1',MODULE+'.wide_code_rank',['qualify'],threads=2,memory=8,seconds=600,disk=.01,
        outputs=[OUT],card='P5',experiment='BDS-P5-wide-rank-qualification-v1',registration=REG,sources=[__file__,metrics.__file__,Path(__file__).with_name('common.py')],category='followup'))


def qualify():
    started=time.monotonic();r=read(REG);checked(r['source']);rng=np.random.default_rng(2026102792);cases=0
    for width in [16,32,96]:
        for scale in [1e-100,1.,1e100]:
            for kind in ['random','duplicates','collapsed','nextafter']:
                refs=rng.normal(size=(257,width))*scale;queries=rng.normal(size=(6,width))*scale
                if kind=='duplicates':refs[::3]=refs[0]
                if kind=='collapsed':refs[:]=refs[0]
                if kind=='nextafter':refs[:]=scale;refs[::2]=np.nextafter(refs[::2],np.inf)
                queries[0]=refs[0];ri=rng.permutation(np.arange(257,dtype=np.int64)*3+1);qi=np.r_[ri[0],np.arange(5,dtype=np.int64)+100000]
                ids=[rng.choice(ri[ri!=q],size=19,replace=False) for q in qi]
                truth=dict(offsets=np.arange(7,dtype=np.int64)*19,ids=np.concatenate(ids),weights=np.full(6*19,15/19),query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)))
                actual=exact(queries,refs,qi,ri,truth,qualified=False);oracle=metrics.score_exact(queries,refs,qi,ri,truth,chunk_rows=31,scaled_fractions=metrics.SCALED_FRACTIONS)
                for key in ['rank_strictly_closer','rank_tie_count','map_top15_reference_positions','map_top15_distance_squared']:np.testing.assert_array_equal(actual[key],oracle[key])
                composed=metrics.score_exact(queries,refs,qi,ri,truth,rank_result=actual,scaled_fractions=metrics.SCALED_FRACTIONS)
                for key in ['recall','actual_budget','coverage']:np.testing.assert_array_equal(composed[key],oracle[key])
                cases+=1
    benchmark={};ri=np.arange(1000000,dtype=np.int64);qi=np.arange(32,dtype=np.int64)+2000000
    for width in [16,32,96]:
        refs=rng.normal(size=(1000000,width));q=rng.normal(size=(32,width));ids=rng.integers(1000000,size=32*15,dtype=np.int64)
        truth=dict(offsets=np.arange(33,dtype=np.int64)*15,ids=ids,weights=np.ones(len(ids)),query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(ri))
        tick=time.monotonic();v=exact(q,refs,qi,ri,truth,qualified=False);elapsed=time.monotonic()-tick
        benchmark[str(width)]=dict(queries=32,references=1000000,wall_seconds=elapsed,forecast4096_wall_seconds=elapsed*128,forecast4096_safety2_wall_seconds=elapsed*256)
        print('width',width,benchmark[str(width)],flush=True)
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),source=bind(__file__),metric=bind(metrics.__file__),qualification_passed=True,
        exhaustive_scalar_cases=cases,benchmark=benchmark,arithmetic='FP64 sequential components; numba fastmath disabled; exact equality in all cases',
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]]()
