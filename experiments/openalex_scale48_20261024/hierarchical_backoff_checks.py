"""Independent scalar conditional probabilities and proper-score oracles."""
import math
import numpy as np
from . import hierarchical_backoff_core as core
from . import bulk_window_routing as previous


def rejected(f):
    try:f()
    except (AssertionError,ValueError,IndexError):return
    raise AssertionError('Invalid hierarchy fixture accepted')


def weight(counts,kind):
    total=sum(int(v) for v in counts)
    if kind=='pseudocount':return total/(total+2)
    return 0. if total==0 else 1-sum(int(v)==1 for v in counts)/total


def literal_hierarchy(counts,anchors,owner,coarse,pop,kind):
    owners=sorted(set(map(int,owner)));parents=sorted(set(map(int,coarse)));result=[]
    for cell in range(len(pop)):
        terms=[];o=int(owner[cell]);c=int(coarse[cell])
        for row in range(15):
            degree=sum(map(int,counts[row]));oc=[sum(int(counts[row,j]) for j in range(len(pop)) if owner[j]==g) for g in owners]
            a=weight(oc,kind);top=a*oc[o]/max(degree,1)+(1-a)*float(int(anchors[row])==o)
            owned=[g for g in parents if any(coarse[j]==g and owner[j]==o for j in range(len(pop)))]
            cc=[sum(int(counts[row,j]) for j in range(len(pop)) if coarse[j]==g) for g in owned]
            beta=weight(cc,kind);subtotal=sum(cc);here=cc[owned.index(c)]
            cp=beta*here/max(subtotal,1)+(1-beta)*sum(int(pop[j]) for j in range(len(pop)) if coarse[j]==c)/sum(int(pop[j]) for j in range(len(pop)) if owner[j]==o)
            members=[j for j in range(len(pop)) if coarse[j]==c];gamma=weight([counts[row,j] for j in members],kind)
            fp=gamma*int(counts[row,cell])/max(here,1)+(1-gamma)*int(pop[cell])/sum(int(pop[j]) for j in members)
            terms.append(top*cp*fp)
        result.append(math.fsum(terms)/15)
    return np.array(result)


def fixture(mode=0):
    nodes=previous.qualification.fixture(4);lo=np.c_[np.arange(4),np.zeros(4)].astype(float);hi=lo+1
    refs=[];owners=[]
    for own in range(4):
        for q in range(4):
            for f in (range(4) if mode==0 else [0,3]):
                point=lo[own]+[.5*(q&1)+.0625+.25*(f&1),.5*(q>>1)+.0625+.25*(f>>1)]
                for _ in range(1+(own+q+f)%3):refs.append(point);owners.append(own)
    refs=np.array(refs);owners=np.array(owners,np.int32)
    coarse=core.parent.parent.refine(nodes,refs,owners,lo,hi);fine=core.parent.refine(coarse,refs)
    return refs,coarse,fine


def run():
    rng=np.random.default_rng(50026);probability_cells=0;proper_checks=0;route_checks=0;monotone=0
    owner=np.repeat(np.arange(3),8);coarse=np.repeat(np.arange(6),4);pop=rng.integers(1,17,24);anchors=rng.integers(0,3,15)
    for mode in range(6):
        counts=rng.integers(0,5,(15,24))
        if mode==0:counts[:]=0
        if mode==1:counts[:]=0;counts[np.arange(15),rng.integers(0,24,15)]=1
        if mode==2:counts*=2
        if mode==3:counts[::3]=0
        if mode==4:counts[:,::2]=0
        degrees=counts.sum(1);hist=np.empty_like(counts,dtype=float)
        for i,d in enumerate(degrees):
            if d:hist[i]=counts[i]/d
            else:hist[i]=np.where(owner==anchors[i],pop/np.bincount(owner,weights=pop)[owner],0.)
        np.testing.assert_array_equal(core.counts_from_histogram(hist,degrees),counts)
        for kind in ['singleton','pseudocount']:
            result,detail=core.hierarchy_distribution(counts,degrees,anchors,owner,coarse,pop,kind)
            expected=literal_hierarchy(counts,anchors,owner,coarse,pop,kind)
            np.testing.assert_allclose(result,expected,rtol=0,atol=2e-15);probability_cells+=len(pop)
            order=rng.permutation(len(pop));permuted,_=core.hierarchy_distribution(counts[:,order],degrees,anchors,owner[order],coarse[order],pop[order],kind)
            np.testing.assert_allclose(permuted,result[order],rtol=0,atol=2e-15)
            assert 0<=detail['mean_top_data_weight']<=1 and 0<=detail['mean_coarse_conditional_data_weight']<=1 and 0<=detail['mean_fine_conditional_data_weight']<=1
            if mode==0 or (mode==1 and kind=='singleton'):
                prior=np.array([np.mean(anchors==o)*pop[j]/pop[owner==o].sum() for j,o in enumerate(owner)])
                np.testing.assert_allclose(result,prior,rtol=0,atol=2e-15)
            if mode==2 and kind=='singleton':np.testing.assert_allclose(result,hist.mean(0),rtol=0,atol=2e-15)
        fine=dict(populations=pop,cell_owner=owner,cell_parent=coarse)
        prior=np.array([np.mean(anchors==o)*pop[j]/pop[owner==o].sum() for j,o in enumerate(owner)])
        predictions,_=core.distributions(fine,hist,degrees,anchors,prior,hist.mean(0))
        old,_=core.old.shrink(hist,degrees,anchors,owner,pop,2.)
        np.testing.assert_array_equal(predictions['posterior_tau2_replay'],old)
        for prediction in predictions.values():
            cells=rng.integers(0,len(pop),16);weights=np.r_[np.ones(14),.5,.5]
            result=core.prediction_metrics(prediction,cells,weights,owner,1)
            expected=math.fsum(float(w/15)*math.fsum((float(p)-(j==int(c)))**2 for j,p in enumerate(prediction)) for c,w in zip(cells,weights))
            np.testing.assert_allclose(result['expected_categorical_Brier'],expected,rtol=0,atol=2e-15)
            assert 0<=result['zero_predicted_truth_mass']<=1 and np.isfinite(list(result.values())).all();proper_checks+=1
    result=core.prediction_metrics(np.array([1.,0.]),np.array([1]),np.array([15.]),np.array([0,1]),0)
    assert result['expected_categorical_Brier']==2 and result['zero_predicted_truth_mass']==1
    np.testing.assert_allclose(result['capped_cross_entropy'],-np.log(1e-12),rtol=0,atol=1e-14)
    for mode in [0,1]:
        refs,coarse,fine=fixture(mode);prepared=core.prepare(fine);prepared_coarse=core.prepare(coarse)
        pop=fine['populations'];owner=fine['cell_owner'];trainowner=np.arange(32,dtype=np.int32)%4
        reference_anchors=np.array([rng.choice(24,15,replace=False) for _ in refs],np.int32)
        fine.update(core.parent.inverted_counts(reference_anchors,fine['reference_cell'],32,len(pop)))
        coarse.update(core.parent.inverted_counts(reference_anchors,coarse['reference_cell'],32,len(coarse['populations'])))
        for trial in range(4):
            selected=np.r_[rng.choice(24,14,replace=False),31].astype(np.int32);ao=trainowner[selected]
            hist=core.anchor_histograms(fine,selected,trainowner,owner,pop);degrees=fine['anchor_degrees'][selected]
            p,h,_=core.source_context(fine,selected,trainowner,owner,pop)
            cp,ch,_=core.source_context(coarse,selected,trainowner,coarse['cell_owner'],coarse['populations'])
            base=np.flatnonzero(np.isin(owner,[0,1] if trial%2 else [0,2,3])).astype(np.int32);controls={}
            for arm in core.ARMS[:3]:
                cells=base
                if arm=='priced_fine075_replay':cells,_=core.parent.allocate(prepared,.25*p+.75*h,pop,owner,0,base,base)
                cover=core.bulk.exact_cover(fine['tree'],cells);payload=int(pop[cells].sum())
                fully=[o for o in np.unique(owner[cells]) if np.isin(np.flatnonzero(owner==o),cells).all()];covered=int(np.isin(ao,fully).sum())
                controls[arm]=dict(marked_leaves=cells,loaded_leaves=cells,window_nodes=cover,marked_anchor_count=covered,covered_anchor_count=covered,
                    loaded_references=payload,marked_reference_count=payload,extra_reference_count=0,request_count=len(cover),
                    cost_proxy=payload+len(refs)/4*len(cover),target_met=covered>=12,overfetch_fallback=False,selected_score_mass=.5,
                    complete_original_owner_count=len(fully),touched_original_owner_count=len(np.unique(owner[cells])))
            args=(fine,coarse,prepared,prepared_coarse,ao,0,controls,p,h,cp,ch,hist,degrees,len(refs)/4)
            results,work=core.route(*args);again,work2=core.route(*args);assert work==work2
            prior,_=core.old.route(*args)
            for key,value in results['posterior_tau2_replay'].items():np.testing.assert_array_equal(value,prior['posterior_tau2'][key])
            predictions,_=core.distributions(fine,hist,degrees,ao,p,h)
            for arm,value in results.items():
                for key,v in value.items():np.testing.assert_array_equal(v,again[arm][key])
                assert value['loaded_references']<=int(pop[base].sum()) and value['request_count']<=8
                assert np.isin(np.flatnonzero(owner==0),value['loaded_leaves']).all()
                np.testing.assert_array_equal(core.bulk.covered_leaves(fine['tree'],value['window_nodes']),np.sort(value['loaded_leaves']))
                if arm in controls:
                    for key,v in value.items():np.testing.assert_array_equal(v,controls[arm][key])
                else:
                    scores=predictions[arm];before=core.parent.parent.budget.canonical_utility(controls['priced_fine075_replay']['loaded_leaves'],scores)
                    after=core.parent.parent.budget.canonical_utility(value['loaded_leaves'],scores)
                    assert after>=before;monotone+=1
                    assert set(work[arm])==set(core.SOLVER_FIELDS)
            route_checks+=1
    rejected(lambda:core.counts_from_histogram(np.ones((15,3))/3,np.ones(15,dtype=int)))
    rejected(lambda:core.data_weight(np.array([0]),np.array([1]),'singleton'))
    rejected(lambda:core.counts_from_histogram(hist*2,degrees))
    rejected(lambda:core.counts_from_histogram(hist,degrees.astype(float)))
    rejected(lambda:core.prediction_metrics(np.array([0.,0.]),np.array([0]),np.array([15.]),np.array([0,1]),0))
    return dict(literal_hierarchical_probability_cells=probability_cells,proper_categorical_Brier_oracles=proper_checks+1,
        zero_degree_and_all_singleton_fallbacks=True,repeated_counts_recover_empirical_singleton_distribution=True,
        flat_tau2_exact_distribution_and_route_replays=True,full_seven_policy_route_fixtures=route_checks,
        candidate_utility_monotonicity_checks=monotone,permuted_fine_cell_order_checks=True,
        hard_payload_mandatory_owner_and_disjoint_covers=True,invalid_inputs_rejected=5)
