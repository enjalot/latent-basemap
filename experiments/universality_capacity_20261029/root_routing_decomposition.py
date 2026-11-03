"""H49: explain fixed-root-version recovery changes from retained exact ranks."""
from .common import *
from . import tapered_root_bulk as parent
from experiments.universality_capacity_20261028 import profiles
import numpy as np
import sys
import time

REG=ROOT/'registrations/hierarchy-root-routing-decomposition-v1.json'
QUAL=ROOT/'reports/hierarchy-root-routing-decomposition-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-root-routing-decomposition-enrollment-v1.json'
EXPERIMENT='UC-B2-H49-root-routing-decomposition-v1'


def directory(ds):return ROOT/'hierarchy'/ds/'root-routing-decomposition-v1'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def fractions(v):
    n=len(v['query_ids']);q=np.repeat(np.arange(n),np.diff(v['truth_offsets']))
    eligible=v['rank_strictly_closer']>=0;assert (v['rank_tie_count'][eligible]>0).all()
    out=np.zeros((len(q),v['actual_budget'].shape[1]),np.float64)
    out[eligible]=np.clip((v['actual_budget'][q[eligible]]-v['rank_strictly_closer'][eligible,None])/v['rank_tie_count'][eligible,None],0,1)
    return q,eligible,out


def decompose(before,after):
    for k in ('query_ids','query_families','truth_offsets','truth_ids','truth_weights','budget_labels','requested_budget'):
        assert np.array_equal(before[k],after[k]),k
    q,ea,a=fractions(before);qq,eb,b=fractions(after);assert np.array_equal(q,qq)
    n=len(before['query_ids']);weights=before['truth_weights']/15
    assert np.all(weights>=0) and np.isfinite(weights).all()
    def reduce(values):
        if values.ndim==1:return np.bincount(q,weights=weights*values,minlength=n)
        return np.stack([reduce(values[:,i]) for i in range(values.shape[1])],axis=1)
    assert np.allclose(reduce(np.ones(len(q))),1,atol=1e-12,rtol=0)
    assert np.allclose(reduce(a),before['recall'],atol=1e-12,rtol=0)
    assert np.allclose(reduce(b),after['recall'],atol=1e-12,rtol=0)
    both=ea&eb;entered=eb&~ea;left=ea&~eb;neither=~ea&~eb
    mass=np.stack([reduce(x) for x in (both,entered,left,neither)],axis=1)
    gained=reduce(b*entered[:,None]);lost=reduce(a*left[:,None])
    common_gain=reduce(np.maximum(b-a,0)*both[:,None]);common_loss=reduce(np.maximum(a-b,0)*both[:,None])
    delta=gained-lost+common_gain-common_loss
    assert np.allclose(mass.sum(1),1,atol=1e-12,rtol=0)
    assert np.allclose(mass[:,0]+mass[:,2],before['coverage'],atol=1e-12,rtol=0)
    assert np.allclose(mass[:,0]+mass[:,1],after['coverage'],atol=1e-12,rtol=0)
    assert np.allclose(delta,after['recall']-before['recall'],atol=1e-12,rtol=0)
    assert np.all(gained<=mass[:,1,None]+1e-12) and np.all(lost<=mass[:,2,None]+1e-12)
    terms=(gained,lost,common_gain,common_loss,delta,mass[:,1,None]-gained,mass[:,2,None]-lost)
    names=['common_visible_source_mass','newly_visible_source_mass','removed_source_mass','invisible_both_source_mass']
    names += [group+':'+str(label) for group in ('new_target_gain','removed_target_loss','common_target_gain','common_target_loss','net_change','unrecovered_new_mass','unrecovered_removed_mass') for label in before['budget_labels']]
    return dict(features=np.concatenate([mass,*terms],axis=1),feature_names=names,query_index=q,old_eligible=ea,new_eligible=eb,common=both)


def qualify():
    registry();n=2;offsets=np.array([0,16,32]);weights=np.tile(np.r_[np.ones(14),.5,.5],2)
    shared=dict(query_ids=np.array([81,82]),query_families=np.array([11,12]),truth_offsets=offsets,truth_ids=np.arange(32),truth_weights=weights,
        budget_labels=np.array(['one','two','four','seven','fifteen','twentyfive']),requested_budget=np.tile([1,2,4,7,15,25],(2,1)))
    examples=[]
    for changed in (False,True):
        strict=np.tile(np.arange(16),2);ties=np.ones(32,np.int64)
        strict[:3]=0;ties[:3]=3;strict[7]=-1;ties[7]=0
        if changed:
            strict[3]=-1;ties[3]=0;strict[7]=0;ties[7]=1;strict[:3]=1;strict[16:20]=2;ties[16:20]=4;strict[20:]=np.arange(6,18)
        v=dict(shared,rank_strictly_closer=strict,rank_tie_count=ties,actual_budget=np.tile([1,2,4,7,15,20 if changed else 18],(n,1)))
        rec=np.zeros((n,6));cov=np.zeros(n)
        for i in range(n):
            for j in range(offsets[i],offsets[i+1]):
                if strict[j]<0:continue
                cov[i]+=weights[j]/15
                for c,budget in enumerate(v['actual_budget'][i]):
                    hits=sum(strict[j]+position<=budget for position in range(1,ties[j]+1))
                    rec[i,c]+=weights[j]/15*hits/ties[j]
        v.update(recall=rec,coverage=cov);examples.append(v)
    v=decompose(*examples);identity=decompose(examples[0],examples[0]);assert np.all(identity['features'][:,4:34]==0)
    assert np.allclose(v['features'][:,1]-v['features'][:,2],examples[1]['coverage']-examples[0]['coverage'],atol=1e-12,rtol=0)
    immutable(QUAL,dict(status='passed',registration=bind(REG),independent_tie_position_enumeration=True,fractional_source_weights=True,entered_removed_common_and_neither_mass=True,
        different_actual_budget_clipping=True,identity_has_zero_recovery_changes=True,all_mass_and_six_budget_reconstruction=True,completed_utc=now()))


def run(ds):
    started=time.monotonic();r=registry();assert read(QUAL)['status']=='passed';inp=r['inputs'][ds];out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    pr=read(checked(inp['projection']));new=np.load(checked(pr['arrays']));pre=read(checked(inp['prepare_16']));role=np.load(checked(pre['roles']))
    selected=role['selected_positions'];ri=np.asarray(role['reference_ids'][:1000000],np.int64);order=np.argsort(ri,kind='stable');sorted_ids=ri[order]
    oldroot=np.load(checked(read(checked(inp['root_projection']))['arrays']));fine=np.load(checked(inp['state_64']));records=[]
    for windows in (16,64):
        bindings=inp['profiles'][str(windows)];before,after=[dict(np.load(checked(read(checked(bindings[k]))['per_query']))) for k in ('before','after')]
        v=decompose(before,after);assert np.array_equal(before['query_ids'],role['query_ids'][selected])
        for k in ('query_pack_positions','boundary','overview_boundary','query_owner'):assert np.array_equal(before[k],after[k]),k
        oldstate=oldroot if windows==16 else fine
        qo=oldstate['query_owner'][selected];qn=new[f'queries_owner_{windows}'][selected]
        ro=oldstate['reference_owner'][:1000000];rn=new[f'reference_owner_{windows}']
        assert np.array_equal(qn,after['routing_owner'])
        positions=np.searchsorted(sorted_ids,before['truth_ids']);assert (positions<len(sorted_ids)).all();positions=order[positions]
        assert np.array_equal(ri[positions],before['truth_ids']);q=v['query_index']
        assert np.array_equal(v['old_eligible'],ro[positions]==qo[q])
        assert np.array_equal(v['new_eligible'],rn[positions]==qn[q])
        assert np.all(before['truth_ids']!=before['query_ids'][q])
        same=qo==qn;old=np.load(checked(inp['retained'][str(windows)]))
        assert np.array_equal(new[f'queries_local_{windows}'][selected[same]],old['queries_dense'][selected[same]])
        targets=np.unique(positions[v['common']&same[q]])
        assert np.array_equal(new[f'reference_local_{windows}'][targets],old['reference_dense'][targets])
        cohorts=dict(all=np.arange(len(qo)),query_owner_unchanged=np.flatnonzero(same),query_owner_changed=np.flatnonzero(~same),
            original_source_boundary=np.flatnonzero(before['boundary']),original_source_interior=np.flatnonzero(~before['boundary']),
            original_overview_boundary=np.flatnonzero(before['overview_boundary']),original_overview_interior=np.flatnonzero(~before['overview_boundary']))
        groups={name:dict(rows=len(ix),intervals=profiles.mean_intervals(v['features'][ix],before['query_families'][ix])) for name,ix in cohorts.items() if len(ix)>=30}
        groups_missing={name:int(len(ix)) for name,ix in cohorts.items() if len(ix)<30}
        p=out/f'windows-{windows}.npz';np.savez_compressed(p,query_ids=before['query_ids'],query_families=before['query_families'],query_owner_unchanged=same,features=v['features'])
        records.append(dict(windows=windows,profiles=bindings,per_query=bind(p),feature_names=v['feature_names'],groups=groups,groups_under30_not_inferred=groups_missing,
            all_source_membership_reconstructed_from_owners=True,unchanged_owner_query_and_common_target_coordinates_exact=True,exact_common_target_coordinate_witnesses=len(targets),
            original_recall_coverage_and_net_change_reconstructed=True))
    immutable(out/'analysis.json',dict(status='complete',scientific_status='complete',registration=bind(REG),dataset=ds,records=records,
        validity='Every six-budget profile and source coverage reconstructs from stored exact fractional-tie ranks; changed visibility matches frozen owner IDs. No new ranking or fit.',
        mechanism='Net recovery equals newly visible target recovery minus removed-target recovery plus common-target gains minus common-target losses. For unchanged-owner queries, common query/target coordinates are exactly fixed: their rank changes can only reflect the changed eligible competitor pool. Changed-owner common-target effects bundle local geometry and competition.',
        utility='Explains the already measured H48 quality tradeoff; no new utility or promotion gate.',
        uncertainty='Conditional2000-family intervals on existing1024 exposed development queries and fixed maps. Owner-change cohorts are post-intervention descriptive subsets, not randomized groups or natural-arrival frequencies.',
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
