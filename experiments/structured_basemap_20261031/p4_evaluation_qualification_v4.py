"""UNINSTALLED independent P4 scorer/cohort/relation synthetic fixtures.

No discovery or CLI. Run only in the admitted first CPU cost stage.
"""
import itertools
import copy
import math
import numpy as np
from . import p4_evaluation_v3 as evaluation
from . import architecture_truth_v1 as truth_tools
from .architecture_rank_qualification_v1 import exhaustive_oracle,compare_rank,compare_profile


def require(value,message):
    if not bool(value):raise AssertionError(message)


def build(q,r,qi,ri,qf,rf):
    return truth_tools.build_truth(q,r,qi,ri,qf,rf,provenance=dict(synthetic='P4-evaluation-scalar-v1'),
        query_batch_rows=2,reference_chunk_rows=11,maximum_tied_entries=10000)


def scalar_geometry(source,mapped,k):
    def orders(values):
        groups=[list(itertools.permutations(np.flatnonzero(values==v))) for v in np.unique(values)]
        return [np.concatenate(v) for v in itertools.product(*groups)]
    all_values=[];n=len(source)+1
    for a in orders(source):
        ra=np.empty(n-1,int);ra[a]=np.arange(1,n)
        for b in orders(mapped):
            rb=np.empty(n-1,int);rb[b]=np.arange(1,n)
            q=len(set(a[:k])&set(b[:k]))/k
            all_values.append([q,((n-1)*q-k)/(n-1-k),
                1-2*sum(max(int(ra[j])-k,0) for j in b[:k])/(k*(2*n-3*k-1)),
                1-2*sum(max(int(rb[j])-k,0) for j in a[:k])/(k*(2*n-3*k-1))])
    return np.asarray([math.fsum(float(v[i]) for v in all_values)/len(all_values) for i in range(4)])


def run_fixture_suite():
    ids=np.arange(32,dtype=np.int64);x=np.zeros((32,3),np.float32);x[:,0]=np.arange(32,dtype=np.float32)
    # Nontrivial tied median: coordinate-only routing leaves unequal children.
    x[:20,0]=0
    tree=evaluation.fit_regions(x,ids);regions,margins=evaluation.route_regions(tree,x)
    root=tree['nodes'][''];require(root['axis']==0 and root['threshold']==0 and root['left_count']==20 and root['right_count']==12,'Tied training median was silently rebalanced')
    require(len(set(regions[:20]))==1 and np.all(margins[:20]==0),'Coincident query inputs gained identity-dependent routing')
    reverse=np.arange(31,-1,-1);again=evaluation.route_regions(tree,x[reverse])
    require(np.array_equal(regions[reverse],again[0]) and np.array_equal(margins[reverse],again[1]),'Cohort batch order changed geometry')
    flat=evaluation.fit_regions(np.zeros((32,3),np.float32),ids)
    rr,mm=evaluation.route_regions(flat,np.zeros((3,3),np.float32))
    require(flat['actual_leaf_count']==1 and rr.tolist()==[0,0,0] and np.isposinf(mm).all(),'Degenerate cohort tree fabricated boundaries')
    require(evaluation.quartiles(np.zeros(8),np.arange(7,-1,-1,dtype=np.int64)).tolist()==[3,3,2,2,1,1,0,0],'Quartile tie/ID law differs')
    ri=(17*np.arange(40,dtype=np.int64))%40+100;rf=ri.copy();qi=ri[[0,1,2]];qf=qi.copy();rf[7]=qf[0]
    r=np.zeros((40,768),np.float32);r[:,0]=np.arange(40,dtype=np.float32)/16;r[15:20]=r[15]
    q=r[[0,1,2]].copy();truth=build(q,r,qi,ri,qf,rf)
    events=evaluation.freeze_relation_events([dict(query_ids=qi,reference_ids=ri,query_families=qf,reference_families=rf,truth=truth)])[0]
    require(events['status']=='complete','Synthetic relation complement unexpectedly unresolved')
    rng=np.random.Generator(np.random.PCG64(2026110141));expected=[]
    scalar_id_order=sorted(range(40),key=lambda i:int(ri[i]))
    for row in range(3):
        lo,hi=truth['offsets'][row:row+2];positive=set(int(v) for v in truth['ids'][lo:hi]);neg=[]
        while len(neg)<16:
            j=scalar_id_order[int(rng.integers(0,40,dtype=np.int64))]
            if ri[j]!=qi[row] and rf[j]!=qf[row] and int(ri[j]) not in positive:neg.append(j)
        expected.append(neg)
        stored=events['positive_positions'][events['positive_offsets'][row]:events['positive_offsets'][row+1]]
        require(ri[stored].tolist()==sorted(positive),'Source positives not stored in stable-ID order')
    require(np.array_equal(events['negative_positions'],expected),'Scalar relation negative order differs')
    parent=r[:,:3].copy();tree=evaluation.fit_regions(parent,ri)
    cohorts=evaluation.make_cohorts(tree,parent[:3],qi,q,r,truth)
    require(np.array_equal(cohorts['support_distance_squared'],np.zeros(3)),'Exact nearest support distances differ')
    cases=[]
    for scenario in ('reversed','all_tied','clustered'):
        mapped=parent[::-1].copy() if scenario=='reversed' else np.zeros((40,3),np.float32) if scenario=='all_tied' else np.floor(parent*4)
        qm=mapped[:3].copy()
        profile,summary,rank=evaluation.complete_profile(q,r,qi,ri,qf,rf,truth,qm,mapped,parent[:3],cohorts,events)
        oracle=exhaustive_oracle(qm,mapped,qi,ri,truth,qf=qf,rf=rf);compare_rank(rank,oracle);compare_profile(profile,oracle,qi,ri,truth,'ceil')
        for row in range(3):
            lo,hi=truth['offsets'][row:row+2];s=oracle['rank_strictly_closer'][lo:hi];t=oracle['rank_tie_count'][lo:hi];w=truth['weights'][lo:hi]
            for column,target in enumerate((1.5,3.75,7.5,11.25,13.5)):
                expected_budget=np.inf
                for budget in range(int(oracle['eligible_reference_count'][row])+1):
                    mass=float(np.sum(w*np.clip((budget-s)/t,0,1),dtype=np.float64))
                    if mass>=target:expected_budget=budget;break
                require(profile['inverse_budgets'][row,column]==expected_budget,'Five inverse targets differ from full budget enumeration')
            selected=oracle['map_top15_reference_positions'][row]
            distances=[]
            for index in selected:
                total=0.
                for column in range(768):
                    delta=float(q[row,column])-float(r[index,column]);total+=delta*delta
                distances.append(total)
            expected_excess=float(np.sum(distances,dtype=np.float64)/15)-truth['source_top15_mean_squared_distance'][row]
            require(profile['source_excess'][row]==expected_excess,'Stable-ID top15 source excess differs')
            def probability(j):
                distance=sum((float(qm[row,d])-float(mapped[j,d]))**2 for d in range(3))
                raw=1/(1+1.9328*distance**.7905)
                return min(float(np.float32(1-1e-7)),max(float(np.float32(1e-7)),raw))
            start,end=events['positive_offsets'][row:row+2]
            pp=events['positive_positions'][start:end];ww=events['positive_weights'][start:end]
            pos=math.fsum(float(weight/15)*(-math.log(probability(j))) for j,weight in zip(pp,ww))
            neg=math.fsum(-math.log1p(-probability(j)) for j in expected[row])/16
            require(math.isclose(profile['relation_loss'][row],.1*pos+.9*neg,rel_tol=3e-6,abs_tol=3e-6),'Native FP32 relation disagrees with independent scalar oracle')
        require(sum(summary['all_region_counts'])==3 and summary['populations']['all']['queries']==3,'Profile lost cohort population')
        cases.append(scenario)
    bad_cohorts=copy.deepcopy(cohorts);bad_cohorts['truth_identity']='0'*64
    bad_events=copy.deepcopy(events);bad_events['reference_families_sha256']='0'*64
    for label,cc,ee,ff in [('cohort-tier',bad_cohorts,events,rf),('event-family',cohorts,bad_events,rf),('truth-family',cohorts,events,rf[::-1].copy())]:
        try:evaluation.complete_profile(q,r,qi,ri,qf,ff,truth,parent[:3],parent,parent[:3],cc,ee)
        except ValueError:pass
        else:raise AssertionError('Malformed full producer join accepted: '+label)
    geometry=[]
    for ds,dm in [([0,0,1,2,2],[0,1,1,2,3]),([0,1,2,3,4],[0,0,0,0,0]),([0,1,2,3,4],[4,3,2,1,0])]:
        ds=np.asarray(ds,float);dm=np.asarray(dm,float)
        for k in (1,2):
            hs,es=evaluation.membership_and_excess(ds,[k]);hm,em=evaluation.membership_and_excess(dm,[k]);qv=float(np.sum(hs*hm)/k);n=6
            got=np.asarray([qv,((n-1)*qv-k)/(n-1-k),1-2*float(np.sum(hm*es))/(k*(2*n-3*k-1)),1-2*float(np.sum(hs*em))/(k*(2*n-3*k-1))])
            want=scalar_geometry(ds,dm,k);require(np.allclose(got,want,rtol=0,atol=2e-13),'Geometry differs from independent full tie permutations')
            geometry.append(dict(k=k,actual=got.tolist(),expected=want.tolist()))
    panel=np.zeros((256,768),np.float32);panel[:,:3]=np.random.Generator(np.random.PCG64(2026110144)).integers(-100000,100000,size=(256,3)).astype(np.float32)
    panelids=np.arange(256,dtype=np.int64)
    distances=truth_tools.ordered_distances(panel,panel)
    require(all(len(np.unique(np.delete(distances[row],row)))==255 for row in range(256)),'The declared untied integer geometry fixture unexpectedly has a tie')
    identity=evaluation.geometry_profile(panel,panel[:,:3].copy(),panelids,panelids)
    require(np.array_equal(identity['per_query'],np.ones((256,5,4))),'Untied identical256point geometry not exact one')
    collapse=evaluation.geometry_profile(panel,np.zeros((256,3),np.float32),panelids,panelids)
    require(np.allclose(collapse['per_query'][:,:,1],0,rtol=0,atol=1e-14),'Collapsed256point map acquired RNX gain')
    retained=dict(profile);retained['inverse_budgets']=np.full_like(profile['inverse_budgets'],np.inf)
    retained_summary=evaluation.summarize(retained,cohorts)
    require(all(value['value']=='positive_infinity' and value['undefined_region_count']==0 for value in retained_summary['equal_nonempty_region_means']['inverse_budgets']),'Equal-region inverse mean discarded unreachable infinity')
    retained['inverse_budgets'][0,0]=np.nan
    require(evaluation.summarize(retained,cohorts)['equal_nonempty_region_means']['inverse_budgets'][0]['value'] is None,'NaN regional inverse was treated as a defined infinity')
    d=evaluation.distribution(np.array([1.,2.,np.inf,np.nan]));require(d['undefined']==1 and d['positive_infinity']==1 and d['quantiles_among_defined']['0.95']=='positive_infinity','Infinity/undefined tails were dropped')
    return dict(status='passed',profile_scenarios=cases,cohort_ties_order_and_degeneracy=True,
        relation_scalar_order_and_weighted_loss=True,permuted_reference_and_distinct_same_family_exclusion=True,all_five_inverse_targets=True,geometry_permutation_oracles=geometry,
        exact256_identity_and_collapse=True,undefined_infinite_tail_preservation=True,
        scope='Synthetic finite arithmetic/provenance checks only; no source-population result or full-card cost.')
