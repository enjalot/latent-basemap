"""UNEXECUTED numerical fixtures for descriptive architecture tail profiles."""
from pathlib import Path
import time
import numpy as np

from . import architecture_tail_profiles_v1 as subject
from .architecture_truth_v1 import build_truth
from .architecture_profiles_v1 import point_window_rank
from experiments.benchmark_20261019.truth import array_sha256
from .durable_common import bind,immutable


def require(condition,message):
    if not condition:raise AssertionError(message)


def inverse_fixture(weights,strict,ties,count):
    return dict(truth_offsets=np.asarray([0,len(weights)],np.int64),truth_weights=np.asarray(weights,np.float64),
        rank_strictly_closer=np.asarray(strict,np.int64),rank_tie_count=np.asarray(ties,np.int64),
        eligible_reference_count=np.asarray([count],np.int64))


def run_fixture_suite(output):
    output=Path(output)
    if output.exists():raise ValueError('Fresh fixture output required')
    output.mkdir(parents=True,exist_ok=False);started=time.monotonic();checks=[]
    p=inverse_fixture([1]*15,[0]*15,[101]*15,101)
    require(np.array_equal(subject.integer_inverse_budgets(p),[[51,91]]),'Whole-reference map tie inverse')
    p=inverse_fixture([1]*15,list(range(15)),[1]*15,20)
    require(np.array_equal(subject.integer_inverse_budgets(p),[[8,14]]),'Integer step inverse')
    p=inverse_fixture([.5]*30,[0]*30,[64]*30,64)
    require(np.array_equal(subject.integer_inverse_budgets(p),[[32,58]]),'Dyadic fractional source/map ties inverse')
    p=inverse_fixture([.5]*30,[0]*30,[60]*30,60)
    # Literal enumeration under the declared stored-FP64 reduction avoids
    # assuming exact rational .9 when the actual terms round to binary floats.
    expected=[next(b for b in range(61) if float(np.sum(np.asarray([.5]*30)*np.clip(b/60,0,1),dtype=np.float64))>=target)
        for target in (7.5,13.5)]
    require(np.array_equal(subject.integer_inverse_budgets(p),[expected]),'Non-dyadic reduction inverse')
    p=inverse_fixture([1]*15,[0]*5+[-1]*10,[5]*5+[0]*10,5)
    require(np.isposinf(subject.integer_inverse_budgets(p)).all(),'Unreachable inverse was clipped')
    p=inverse_fixture([1]*15,[0]*9+[-1]*6,[9]*9+[0]*6,9)
    got=subject.integer_inverse_budgets(p)
    require(got[0,0]==8 and np.isposinf(got[0,1]),'Partly reachable inverse')
    checks.append(dict(name='inverse_minimum_integer_fractional_and_unreachable',status='passed'))

    d=subject.distribution([1,2,np.inf,np.nan])
    require(d['total']==4 and d['defined']==3 and d['undefined']==1 and d['positive_infinity']==1,'Population counts')
    require(d['p50_among_defined']==2 and d['p95_among_defined']=='positive_infinity','Infinity was dropped')
    require(d['conditional_finite_p50']==1 and d['finite_fraction_all_queries']==.5,'Finite conditional scope')
    require(subject.distribution([])['mean_among_defined'] is None,'Empty population became zero')
    require(subject.quantile([1,2,3,4],.5)==2,'Interpolated quantile')
    checks.append(dict(name='quantile_undefined_and_infinity_population',status='passed'))

    qi=np.asarray([200,100,500,400,300,900,800,700],np.int64)
    truth=dict(cutoff=np.ones(8,np.float64),boundary_source_count=np.asarray([1,2,1,2,1,2,1,2],np.int64))
    regions=np.asarray([0,0,1,1,2,2,3,3],np.int64)
    got=subject.common_cohorts(qi,truth,regions)
    order=np.argsort(qi)
    require(np.array_equal(got['source_radius_quartile'][order],[0,0,1,1,2,2,3,3]),'Cohort stable-ID cutoff ties')
    require(np.array_equal(got['source_boundary_multiple'],[False,True]*4),'Source-boundary cohorts')
    checks.append(dict(name='fixed_source_and_inherited_cohorts',status='passed'))

    r=np.column_stack((np.arange(40),np.zeros(40))).astype(np.float32)
    q=np.asarray([[0,0],[10.5,0]],np.float32)
    ri=np.arange(1000,1040,dtype=np.int64);qi=np.asarray([1000,2001],np.int64)
    rf=ri.copy();qf=qi.copy()
    truth=build_truth(q,r,qi,ri,qf,rf,provenance=dict(synthetic=True,identity='tail-fixture-v1'),
        query_batch_rows=2,reference_chunk_rows=7,maximum_tied_entries=200)
    rank=point_window_rank(q,r,qi,ri,truth,query_families=qf,reference_families=rf)
    profile,summary=subject.complete_current_profile(q,r,qi,ri,truth,rank,query_families=qf,
        reference_families=rf,root_regions=np.asarray([0,1],np.int64),budget_rounding_rule='ceil')
    require(np.array_equal(profile['map_top15_source_excess'],[0,0]),'Identical source/map excess')
    require(np.array_equal(profile['map_top15_source_mean_ratio'],[1,1]),'Identical source/map ratio')
    require(summary['populations']['all']['queries']==2 and summary['populations']['R0_region_15']['queries']==0,'Cohort denominator')
    require(np.array_equal(profile['zero_recovery'],profile['recall']==0),'Zero-recovery identity')
    require(np.array_equal(profile['inverse_budget_50_90'],[[8,14],[8,14]]),'Full rank/profile inverse join')
    checks.append(dict(name='complete_current_source_map_profile',status='passed'))

    # Reverse reference coordinates while keeping their stable/source IDs.
    # Independent scalar sorting and source distances must show nonzero loss.
    reversed_map=r[::-1].copy()
    rank=point_window_rank(q,reversed_map,qi,ri,truth,query_families=qf,reference_families=rf)
    changed_profile,_=subject.complete_current_profile(q,r,qi,ri,truth,rank,query_families=qf,
        reference_families=rf,root_regions=np.asarray([0,1],np.int64),budget_rounding_rule='ceil')
    expected_excess=[];expected_ratio=[]
    for row in range(len(q)):
        legal=[j for j in range(len(r)) if ri[j]!=qi[row] and rf[j]!=qf[row]]
        def distance(a,b):return (float(a[0])-float(b[0]))**2+(float(a[1])-float(b[1]))**2
        chosen=sorted(legal,key=lambda j:(distance(q[row],reversed_map[j]),int(ri[j])))[:15]
        selected_mean=sum(distance(q[row],r[j]) for j in chosen)/15
        source_mean=sum(sorted(distance(q[row],r[j]) for j in legal)[:15])/15
        expected_excess.append(selected_mean-source_mean);expected_ratio.append(selected_mean/source_mean)
    require(np.all(np.asarray(expected_excess)>0),'Nonzero oracle witness collapsed')
    require(np.array_equal(changed_profile['map_top15_source_excess'],expected_excess),'Independent nonzero source excess')
    require(np.array_equal(changed_profile['map_top15_source_mean_ratio'],expected_ratio),'Independent nonunit source ratio')
    buffer=np.empty((15,2),np.float32)
    class ReusedReader:
        def __init__(self,rows):self.rows=rows;self.shape=rows.shape
        def __len__(self):return len(self.rows)
        def __getitem__(self,positions):
            buffer[:len(positions)]=self.rows[positions]
            return buffer[:len(positions)]
    reused=subject.source_excess(ReusedReader(q),ReusedReader(r),changed_profile,truth)
    require(np.array_equal(reused['map_top15_source_excess'],expected_excess),'Shared reader buffer corrupted source excess')
    checks.append(dict(name='nonzero_source_excess_and_shared_buffer_oracle',status='passed'))

    # The local view has fewer than15 candidates: fractional recall remains
    # meaningful, but its diagnostic top15 source mean is explicitly missing.
    rc=np.ones(40,np.int64);rc[:4]=0;qc=np.zeros(2,np.int64)
    rank=point_window_rank(q,r,qi,ri,truth,query_families=qf,reference_families=rf,query_charts=qc,reference_charts=rc)
    profile,_=subject.complete_current_profile(q,r,qi,ri,truth,rank,query_families=qf,
        reference_families=rf,root_regions=np.asarray([0,1],np.int64),query_charts=qc,reference_charts=rc,budget_rounding_rule='ceil')
    require(np.isnan(profile['map_top15_source_excess']).all(),'Incomplete returned top15 silently filled')
    require(np.array_equal(profile['map_top15_returned_count'],[3,4]),'Incomplete returned count')
    require(np.isposinf(profile['inverse_budget_50_90']).all(),'Excluded full truth silently renormalized')
    checks.append(dict(name='local_coverage_and_partial_top15',status='passed'))

    # At zero source distance, finite excess is defined; ratio is not.
    qz=np.zeros((1,2),np.float32);rz=np.zeros((20,2),np.float32)
    qiz=np.asarray([2000],np.int64);riz=np.arange(20,dtype=np.int64)
    tz=build_truth(qz,rz,qiz,riz,qiz,riz,provenance=dict(synthetic=True,identity='all-zero-tail-v1'),
        query_batch_rows=1,reference_chunk_rows=5,maximum_tied_entries=100)
    rank=point_window_rank(qz,rz,qiz,riz,tz,query_families=qiz,reference_families=riz)
    p,_=subject.complete_current_profile(qz,rz,qiz,riz,tz,rank,query_families=qiz,
        reference_families=riz,root_regions=np.asarray([0],np.int64),budget_rounding_rule='ceil')
    require(p['map_top15_source_excess'][0]==0 and np.isnan(p['map_top15_source_mean_ratio'][0]),'Zero source denominator handling')
    changed=dict(tz);changed['query_families_sha256']='wrong'
    try:
        subject.complete_current_profile(qz,rz,qiz,riz,changed,rank,query_families=qiz,
            reference_families=riz,root_regions=np.asarray([0],np.int64),budget_rounding_rule='ceil')
    except ValueError:pass
    else:raise AssertionError('Changed complete truth binding accepted')
    # A newly self-consistent content digest still cannot replace role/family
    # equality with the explicit query/reference inputs.
    for key,value in [('query_families_sha256',qiz+1),('reference_ids_ordered_sha256',riz[::-1])]:
        changed=dict(tz);changed[key]=array_sha256(value)
        changed['complete_truth_identity']=subject.complete_truth_identity(changed)
        try:
            subject.complete_current_profile(qz,rz,qiz,riz,changed,rank,query_families=qiz,
                reference_families=riz,root_regions=np.asarray([0],np.int64),budget_rounding_rule='ceil')
        except ValueError:pass
        else:raise AssertionError('Consistently rehashed incorrect role/family accepted')
    checks.append(dict(name='zero_denominator_and_complete_identity_guard',status='passed'))
    result=dict(schema='architecture-tail-fixture-v1',status='passed',checks=checks,fixture_groups=len(checks),
        elapsed_seconds=time.monotonic()-started,sources=[bind(subject.__file__),bind(__file__)],
        scope='Synthetic descriptive current-reference tails/cohorts/source-excess only; no uncertainty, fixed-original density, collision, serving, large-population cost or scientific qualification.')
    immutable(output/'report.json',result)
    return result
