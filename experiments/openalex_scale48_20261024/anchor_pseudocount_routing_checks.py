"""Literal per-anchor posterior-count and complete-routing oracles for R46."""
import math
import numpy as np
from . import anchor_pseudocount_routing_core as core
from . import bulk_window_routing as previous


def rejected(function):
    try:function()
    except (AssertionError,ValueError,IndexError):return
    raise AssertionError('invalid fixture accepted')


def literal_scores(hist,degrees,anchor_owners,owner,pop,tau):
    result=[]
    for c in range(len(pop)):
        total=sum(int(pop[j]) for j in range(len(pop)) if int(owner[j])==int(owner[c]))
        result.append(math.fsum((int(degrees[a])*float(hist[a,c])+tau*(int(pop[c])/total if int(anchor_owners[a])==int(owner[c]) else 0.))/(int(degrees[a])+tau) for a in range(15))/15)
    return np.array(result)


def core_oracles():
    rng=np.random.default_rng(46026);incidence_rows=posterior_cells=routes=improvements=equal_degree=zero_degree=0
    for mode in [0,1]:
        nodes=previous.qualification.fixture(4);lo=np.c_[np.arange(4),np.zeros(4)].astype(float);hi=lo+1
        refs=[];owners=[]
        for own in range(4):
            for q in range(4):
                for f in (range(4) if mode==0 else [0,3]):
                    point=lo[own]+[.5*(q&1)+.0625+.25*(f&1),.5*(q>>1)+.0625+.25*(f>>1)]
                    for _ in range(1+(own+q+f)%3):refs.append(point);owners.append(own)
        refs=np.array(refs);owners=np.array(owners,np.int32)
        coarse=core.parent.parent.refine(nodes,refs,owners,lo,hi);fine=core.parent.refine(coarse,refs)
        prepared=core.prepare(fine);prepared_coarse=core.prepare(coarse)
        pop=fine['populations'];owner=fine['cell_owner'];nf=len(pop);trainowner=np.arange(32,dtype=np.int32)%4
        anchors=np.array([rng.choice(24,15,replace=False) for _ in refs],np.int32)
        fine.update(core.parent.inverted_counts(anchors,fine['reference_cell'],32,nf))
        coarse.update(core.parent.inverted_counts(anchors,coarse['reference_cell'],32,len(coarse['populations'])))
        for trial in range(8):
            query=np.r_[rng.choice(24,14,replace=False),31].astype(np.int32)
            hist=core.anchor_histograms(fine,query,trainowner,owner,pop);degrees=fine['anchor_degrees'][query]
            expected=np.zeros_like(hist);literal_degrees=[]
            for a,anchor in enumerate(query):
                rows=[r for r in range(len(refs)) if anchor in anchors[r]];literal_degrees.append(len(rows))
                if not rows:rows=[r for r in range(len(refs)) if int(owner[fine['reference_cell'][r]])==int(trainowner[anchor])]
                for r in rows:expected[a,int(fine['reference_cell'][r])]+=1/len(rows)
            np.testing.assert_array_equal(degrees,literal_degrees)
            np.testing.assert_allclose(hist,expected,rtol=0,atol=2e-14);incidence_rows+=15
            p,h,_=core.source_context(fine,query,trainowner,owner,pop)
            cp,ch,_=core.source_context(coarse,query,trainowner,coarse['cell_owner'],coarse['populations'])
            np.testing.assert_allclose(hist.mean(0),h,rtol=0,atol=2e-14)
            for tau in [1.,2.,4.,8.]:
                scores,weights=core.shrink(hist,degrees,trainowner[query],owner,pop,tau)
                np.testing.assert_allclose(scores,literal_scores(hist,degrees,trainowner[query],owner,pop,tau),rtol=0,atol=2e-14)
                np.testing.assert_allclose(weights,[int(d)/(int(d)+tau) for d in degrees],rtol=0,atol=0);posterior_cells+=nf
                equal,_=core.shrink(hist,np.full(15,7,np.int64),trainowner[query],owner,pop,tau)
                alpha=7/(7+tau);np.testing.assert_allclose(equal,(1-alpha)*p+alpha*h,rtol=0,atol=2e-14);equal_degree+=1
                zero,_=core.shrink(hist,np.zeros(15,np.int64),trainowner[query],owner,pop,tau)
                np.testing.assert_allclose(zero,p,rtol=0,atol=2e-14);zero_degree+=1
            base=np.flatnonzero(np.isin(owner,[0,1] if trial%2 else [0,2,3])).astype(np.int32)
            mandatory=np.flatnonzero(owner==0).astype(np.int32);controls={}
            for arm in core.ARMS[:3]:
                selected=base
                if arm=='priced_fine075_replay':selected,_=core.parent.allocate(prepared,.25*p+.75*h,pop,owner,0,base,base)
                cover=core.bulk.exact_cover(fine['tree'],selected);payload=int(pop[selected].sum())
                full=[o for o in np.unique(owner[selected]) if np.isin(np.flatnonzero(owner==o),selected).all()]
                count=int(np.isin(trainowner[query],full).sum())
                controls[arm]=dict(marked_leaves=selected,loaded_leaves=selected,window_nodes=cover,
                    marked_anchor_count=count,covered_anchor_count=count,loaded_references=payload,
                    marked_reference_count=payload,extra_reference_count=0,request_count=len(cover),
                    cost_proxy=payload+len(refs)/4*len(cover),target_met=count>=12,overfetch_fallback=False,
                    selected_score_mass=.5,complete_original_owner_count=len(full),touched_original_owner_count=len(np.unique(owner[selected])))
            args=(fine,coarse,prepared,prepared_coarse,trainowner[query],0,controls,p,h,cp,ch,hist,degrees,len(refs)/4)
            result,work=core.route(*args);again,work2=core.route(*args);assert work==work2
            for arm,value in result.items():
                for k,v in value.items():np.testing.assert_array_equal(v,again[arm][k])
                assert value['loaded_references']<=int(pop[base].sum()) and value['request_count']<=8
                assert np.isin(mandatory,value['loaded_leaves']).all()
                np.testing.assert_array_equal(core.bulk.covered_leaves(fine['tree'],value['window_nodes']),np.sort(value['loaded_leaves']))
                if arm in controls:
                    for k,v in value.items():np.testing.assert_array_equal(v,controls[arm][k])
                else:
                    policy=next(p for p in core.POLICIES if p['arm']==arm)
                    s,w=core.shrink(hist,degrees,trainowner[query],owner,pop,policy['tau'])
                    if policy['kind']=='mean_weight_control':s=(1-w.mean())*p+w.mean()*h
                    inc=controls['priced_fine075_replay']['loaded_leaves'];selected=value['loaded_leaves']
                    before=core.parent.parent.budget.canonical_utility(inc,s);after=core.parent.parent.budget.canonical_utility(selected,s)
                    assert after>=before;improvements+=int(after>before)
                    np.testing.assert_allclose(value['selected_score_mass'],math.fsum(float(s[j]) for j in selected),rtol=0,atol=2e-14)
            routes+=1
        for tau in [1.,2.,4.,8.]:
            scores,_=core.shrink(hist,degrees,trainowner[query],owner,pop,tau)
            selected,stats=core.parent.allocate(prepared,scores,pop,owner,0,mandatory,mandatory)
            np.testing.assert_array_equal(selected,mandatory)
        rejected(lambda:core.shrink(hist,degrees,trainowner[query],owner,pop,0.))
        rejected(lambda:core.shrink(hist,degrees,trainowner[query],owner,pop,float('nan')))
        rejected(lambda:core.shrink(hist,degrees.astype(float),trainowner[query],owner,pop,2.))
        rejected(lambda:core.shrink(hist,-np.ones(15,np.int64),trainowner[query],owner,pop,2.))
        rejected(lambda:core.shrink(hist,degrees[:-1],trainowner[query],owner,pop,2.))
        rejected(lambda:core.shrink(hist,degrees,np.full(15,99,np.int32),owner,pop,2.))
        rejected(lambda:core.shrink(hist,degrees,trainowner[query],owner,np.zeros_like(pop),2.))
        rejected(lambda:core.shrink(hist*2,degrees,trainowner[query],owner,pop,2.))
        rejected(lambda:core.shrink(np.full_like(hist,np.nan),degrees,trainowner[query],owner,pop,2.))
    return dict(literal_anchor_histogram_rows=incidence_rows,literal_posterior_cell_checks=posterior_cells,
        zero_degree_fallback_in_every_fixture=True,equal_degree_reduces_to_fixed_mixture=equal_degree,
        all_zero_degree_recovers_owner_prior=zero_degree,full_eight_policy_fixtures=routes,
        strict_objective_improvements=improvements,mandatory_only_cases=8,invalid_inputs_rejected=18,
        deterministic_replay_and_hard_bounds_verified=True)
