"""UNEXECUTED numerical fixtures for P3 fractional severity/inverse arithmetic.

No CLI/admission. May run only in a prospectively registered B numerical
qualification after the controls barrier, under its complete source snapshot.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from .architecture_truth_v1 import build_truth,complete_truth_identity
from .architecture_rank_v1 import exact_map_rank_tree
from .architecture_inverse_v1 import inverse_mass_thresholds
from .p3_tail_profiles_v1 import severity,p95_severity_flag,P3_TARGET_MASSES
from .durable_common import bind,immutable


def require(value,message):
    if not value:raise AssertionError(message)


def reject(call):
    try:call()
    except (ValueError,TypeError):return
    raise AssertionError('Malformed input was accepted')


def squared(a,b):
    value=(float(a[0])-float(b[0]))**2
    for dimension in range(1,len(a)):
        value=value+(float(a[dimension])-float(b[dimension]))**2
    return value


def oracle(qs,rs,qm,rm,qi,ri,qf,rf):
    result=[];stable=[]
    for q in range(len(qi)):
        eligible=[i for i in range(len(ri)) if ri[i]!=qi[q] and rf[i]!=qf[q]]
        source={i:squared(qs[q],rs[i]) for i in eligible}
        source_cutoff=sorted(source.values())[14]
        distance={i:squared(qm[q],rm[i]) for i in eligible}
        k=min(15,len(eligible));cutoff=sorted(distance.values())[k-1]
        below=sum(distance[i]<cutoff for i in eligible);ties=sum(distance[i]==cutoff for i in eligible)
        probability=(k-below)/ties
        result.append(math.fsum((1. if distance[i]<cutoff else probability if distance[i]==cutoff else 0.)*
            max(source[i]-source_cutoff,0.) for i in eligible)/k)
        first=sorted(eligible,key=lambda i:(distance[i],int(ri[i])))[:k]
        stable.append(math.fsum(max(source[i]-source_cutoff,0.) for i in first)/k)
    return np.asarray(result),np.asarray(stable)


def calculation(qs,rs,qm,rm,qi,ri,qf,rf,*,readers=None,declared_dimension=None,truth_policy_override=None):
    truth=build_truth(qs,rs,qi,ri,qf,rf,provenance={'synthetic_fixture':'P3-severity-v1'},
        query_batch_rows=2,reference_chunk_rows=257,maximum_tied_entries=100000)
    if truth_policy_override:
        truth.update(truth_policy_override);truth['complete_truth_identity']=complete_truth_identity(truth)
    rank=exact_map_rank_tree(qm,rm,qi,ri,truth,query_families=qf,reference_families=rf)
    return severity(*(readers or (qs,rs)),qm,rm,qi,ri,truth,rank,
        query_families=qf,reference_families=rf,budget_rounding_rule='ceil',
        expected_dimension=qm.shape[1] if declared_dimension is None else declared_dimension)


def run_fixture_suite(output):
    output=Path(output)
    if output.exists():raise FileExistsError('Each qualified attempt needs a new fixture scope')
    output.mkdir(parents=True)
    checks=[]
    n=37;rs=np.column_stack((np.arange(n),np.arange(n)%5)).astype(np.float32)
    qs=np.asarray([[0,0],[3,1]],np.float32);qi=np.asarray([9001,9002],np.int64)
    ri=np.arange(10001,10001+n,dtype=np.int64);qf=np.asarray([7,8],np.int64);rf=np.arange(100,100+n,dtype=np.int64)
    rf[[0,5]]=7;rf[[1,6]]=8
    qm=np.zeros((2,3),np.float32);rm=np.zeros((n,3),np.float32)
    value=calculation(qs,rs,qm,rm,qi,ri,qf,rf);expected,stable=oracle(qs,rs,qm,rm,qi,ri,qf,rf)
    require(np.allclose(value['severity'],expected,rtol=1e-14,atol=1e-12),'All-map-tie severity differs from independent scalar oracle')
    require(np.all(value['severity']>stable),'Stable-ID tie truncation canary did not distinguish the two metrics')
    require(np.array_equal(value['map_top15_boundary_count'],np.asarray([35,35])),'Whole-family excluded references entered the fractional boundary')
    checks.append('all_map_ties_include_every_legal_member_not_stable_id_top15')
    rm[5:,0]=1
    mixed=calculation(qs,rs,qm,rm,qi,ri,qf,rf);expected,_=oracle(qs,rs,qm,rm,qi,ri,qf,rf)
    require(np.allclose(mixed['severity'],expected,rtol=1e-14,atol=1e-12),'Mixed strict/boundary severity differs')
    order=np.arange(n-1,-1,-1)
    permuted=calculation(qs,rs[order],qm,rm[order],qi,ri[order],qf,rf[order])
    require(np.allclose(permuted['severity'],mixed['severity'],rtol=1e-14,atol=1e-12),'Reference reorder changed the scientific severity')
    checks.append('mixed_strict_boundary_reference_permutation')
    # Higher coordinates must influence the actual profile. Uniform scaling
    # leaves ranks invariant and needs its separate projection qualification.
    dimension_results={}
    for dimension in (3,32):
        high_query=np.zeros((2,dimension),np.float32);high_query[1,-1]=.5
        high_reference=np.zeros((n,dimension),np.float32)
        high_reference[:,0]=np.arange(n)%3;high_reference[:,-1]=(np.arange(n)%7)/8
        if dimension==32:high_reference[:,16]=(np.arange(n)%11)/16
        higher=calculation(qs,rs,high_query,high_reference,qi,ri,qf,rf,declared_dimension=dimension)
        higher_expected,_=oracle(qs,rs,high_query,high_reference,qi,ri,qf,rf)
        truncated_expected,_=oracle(qs,rs,high_query[:,:2],high_reference[:,:2],qi,ri,qf,rf)
        require(not np.allclose(higher_expected,truncated_expected,rtol=1e-14,atol=1e-12),'Higher-coordinate canary does not distinguish2D truncation')
        require(np.allclose(higher['severity'],higher_expected,rtol=1e-14,atol=1e-12),'Nonzero3D/32D coordinate oracle differs')
        require(higher['identity']['map_dimension']==dimension,'Profile dimension not recorded')
        dimension_results[str(dimension)]=higher['severity'].tolist()
    reject(lambda:calculation(qs,rs,qm[:,:2],rm[:,:2],qi,ri,qf,rf,declared_dimension=3))
    reject(lambda:calculation(qs,rs,qm,rm,qi,ri,qf,rf,declared_dimension=32))
    reject(lambda:calculation(qs,rs,qm,rm,qi,ri,qf,rf,declared_dimension=2))
    checks.append('declared3D_and32D_nonzero_higher_coordinate_oracles_and_wrong_dimension_guards')
    for key in ('metric','backend','distance_arithmetic','tie_policy'):
        reject(lambda key=key:calculation(qs,rs,qm,rm,qi,ri,qf,rf,truth_policy_override={key:'unsupported-policy'}))
    checks.append('self_consistently_rehashed_unsupported_source_metric_backend_arithmetic_and_ties_rejected')
    class Reused:
        def __init__(self,array,buffer):self.array=array;self.buffer=buffer;self.shape=array.shape
        def __len__(self):return len(self.array)
        def __getitem__(self,index):
            value=self.array[index];self.buffer[:len(value)]=value;return self.buffer[:len(value)]
    buffer=np.empty((16384,2),np.float32)
    reused=calculation(qs,rs,qm,rm,qi,ri,qf,rf,readers=(Reused(qs,buffer),Reused(rs,buffer)))
    require(np.array_equal(reused['severity'],mixed['severity']),'Reference gather overwrote the owned query row')
    large_n=16391;large_source=np.column_stack((np.arange(large_n)%23,np.arange(large_n)%11)).astype(np.float32)
    large_map=np.zeros((large_n,3),np.float32);large_ids=np.arange(20000,20000+large_n,dtype=np.int64)
    large_families=large_ids.copy();large=calculation(qs[:1],large_source,qm[:1],large_map,qi[:1],large_ids,qf[:1],large_families)
    large_expected,_=oracle(qs[:1],large_source,qm[:1],large_map,qi[:1],large_ids,qf[:1],large_families)
    require(np.allclose(large['severity'],large_expected,rtol=1e-14,atol=1e-12),'Cross-chunk all-tie reduction differs')
    require(large['source_rows_read']==large_n and int(large['map_top15_boundary_count'][0])==large_n,'Large tied support was truncated')
    checks.append('reused_reader_buffer_and_cross_chunk_full_tie_support')
    profile=dict(truth_offsets=np.asarray([0,15],np.int64),truth_weights=np.ones(15,np.float64),
        rank_strictly_closer=np.zeros(15,np.int64),rank_tie_count=np.full(15,64,np.int64),eligible_reference_count=np.asarray([64],np.int64))
    for masses in (P3_TARGET_MASSES,(1.,3.,5.,10.,15.)):
        inverse=inverse_mass_thresholds(profile,masses)['inverse_budgets'][0]
        expected=[]
        for target in masses:
            feasible=[b for b in range(65) if float(np.sum(profile['truth_weights']*np.clip((b-profile['rank_strictly_closer'])/profile['rank_tie_count'],0,1),dtype=np.float64))>=target]
            expected.append(min(feasible) if feasible else math.inf)
        require(np.array_equal(inverse,np.asarray(expected)),'Inverse differs from exhaustive every-integer arithmetic oracle')
    absent={key:value.copy() for key,value in profile.items()};absent['rank_strictly_closer'][2:]=-1;absent['rank_tie_count'][2:]=0
    unreachable=inverse_mass_thresholds(absent,P3_TARGET_MASSES)
    require(np.isposinf(unreachable['inverse_budgets'][0,1:]).all(),'Unreachable inverse mass was replaced by a finite budget')
    checks.append('all_registered_inverse_targets_match_every_integer_enumeration_with_unreachable_mass')
    below_cases=0;non_dyadic=[]
    for count in range(17,128):
        weights=np.full(count,15/count,np.float64)
        non=dict(truth_offsets=np.asarray([0,count],np.int64),truth_weights=weights,
            rank_strictly_closer=np.arange(count,dtype=np.int64),rank_tie_count=np.ones(count,np.int64),eligible_reference_count=np.asarray([count],np.int64))
        actual=inverse_mass_thresholds(non,(15.,));total=float(np.sum(weights,dtype=np.float64))
        if total<15:
            below_cases+=1;require(np.isposinf(actual['inverse_budgets'][0,0]),'Primitive silently rounded full source mass up to15')
            non_dyadic.append(dict(tie_count=count,stored_sum=total))
    require(below_cases>0,'Non-dyadic target1 ambiguity canary did not exercise a below15 sum')
    checks.append('non_dyadic_full_mass_ambiguity_is_exposed_not_repaired')
    require(p95_severity_flag(0.,0.)['flag'] is False,'Zero/zero severity flagged')
    require(p95_severity_flag(1.,0.)['flag'] is True and p95_severity_flag(1.,0.)['relative_change'] is None,'Zero-control severity rule differs')
    require(p95_severity_flag(1.1,1.)['flag'] is False and p95_severity_flag(1.10001,1.)['flag'] is True,'Strict10percent flag changed')
    reject(lambda:p95_severity_flag(float('nan'),0.));reject(lambda:inverse_mass_thresholds(profile,(0.,)))
    broken={key:value.copy() for key,value in profile.items()};broken['rank_tie_count'][0]=65
    reject(lambda:inverse_mass_thresholds(broken,(1.,)))
    checks.append('zero_control_strict_severity_flag_and_malformed_inverse_guards')
    report=dict(status='passed',checks=checks,non_dyadic_full_mass_examples=non_dyadic,dimension_results=dimension_results,
        sources=[bind(Path(__file__).with_name(name+'.py')) for name in ('architecture_inverse_v1','p3_tail_profiles_v1','p3_tail_qualification_v1')],
        scope='Synthetic numerical qualification only. M4 target1 registration remains unresolved; no real-data forecast, model comparison, native placement or admission follows.')
    immutable(output/'complete.json',report);return report
