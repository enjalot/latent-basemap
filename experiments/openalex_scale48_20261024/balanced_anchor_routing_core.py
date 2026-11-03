"""R44: mixture controls and concave coverage of separate source anchors."""
import numpy as np
from . import priced_fine_routing_core as parent

bulk=parent.bulk
prepare=parent.prepare
source_context=parent.source_context
CONTEXT_FIELDS=parent.CONTEXT_FIELDS
POLICIES=[dict(arm='bulk12_replay',kind='control',alpha=0.,tau=0.),
    dict(arm='mixed050_replay',kind='control',alpha=.5,tau=0.),
    dict(arm='priced_fine075_replay',kind='control',alpha=.75,tau=0.),
    dict(arm='priced_quadrant075',kind='linear_coarse',alpha=.75,tau=0.),
    dict(arm='priced_quadrant100',kind='linear_coarse',alpha=1.,tau=0.),
    dict(arm='priced_fine100',kind='linear_fine',alpha=1.,tau=0.),
    dict(arm='balanced075_tau01',kind='balanced_fine',alpha=.75,tau=.1),
    dict(arm='balanced075_tau1',kind='balanced_fine',alpha=.75,tau=1.)]
ARMS=[p['arm'] for p in POLICIES]
TARGETS={a:12 for a in ARMS}
SOLVER_FIELDS=['proxy_before','proxy_after','attempted_steps','accepted_steps','grid_calls',
    'grid_evaluations_total','feasible_grid_proposals_total','distinct_feasible_unions_total',
    'incumbent_retained','original_payload_budget','last_gradient_incumbent_utility','last_gradient_selected_utility']


def anchor_histograms(index,anchors,training_owner,cell_owner,populations):
    anchors=np.asarray(anchors);owner=np.asarray(cell_owner);pop=np.asarray(populations)
    assert anchors.shape==(15,) and anchors.dtype.kind in 'iu' and len(np.unique(anchors))==15
    assert ((anchors>=0)&(anchors<len(index['anchor_degrees']))).all()
    assert owner.shape==pop.shape and owner.ndim==1 and owner.dtype.kind in 'iu' and (owner>=0).all()
    assert pop.dtype.kind in 'iu' and (pop>0).all() and len(training_owner)==len(index['anchor_degrees'])
    assert np.asarray(training_owner).dtype.kind in 'iu'
    assert np.isin(training_owner[anchors],owner).all()
    original_population=np.bincount(owner,weights=pop);share=pop/original_population[owner]
    hist=np.zeros((15,len(pop)),np.float64)
    for row,anchor in enumerate(anchors):
        first,last=map(int,index['anchor_offsets'][anchor:anchor+2]);degree=int(index['anchor_degrees'][anchor])
        cells=index['anchor_cells'][first:last];counts=index['anchor_counts'][first:last]
        assert degree>=0 and counts.sum()==degree and len(np.unique(cells))==len(cells)
        assert cells.dtype.kind in 'iu' and ((cells>=0)&(cells<len(pop))).all()
        assert counts.dtype.kind in 'iu' and (counts>0).all()
        if degree:hist[row,cells]=counts/degree
        else:
            keep=owner==training_owner[anchor];hist[row,keep]=share[keep]
    np.testing.assert_allclose(hist.sum(1),1.,rtol=0,atol=2e-14)
    assert np.isfinite(hist).all() and (hist>=0).all()
    return hist


def coverage_value(selected,p,hist,tau):
    assert tau>0 and np.isfinite(tau)
    covered=np.array([parent.parent.budget.canonical_utility(selected,row) for row in hist])
    value=.25*parent.parent.budget.canonical_utility(selected,p)+.75*float(np.log1p(covered/tau).mean())/np.log1p(1/tau)
    return float(value),covered


def coverage_gradient(p,hist,covered,tau):
    assert tau>0 and np.isfinite(tau)
    return .25*p+.75*np.sum(hist/(tau+covered)[:,None],axis=0)/(15*np.log1p(1/tau))


def linear_stats(raw):
    return dict(proxy_before=raw['incumbent_utility'],proxy_after=raw['selected_utility'],
        attempted_steps=1,accepted_steps=int(not raw['incumbent_retained']),grid_calls=int(raw['grid_evaluations']>0),
        grid_evaluations_total=raw['grid_evaluations'],feasible_grid_proposals_total=raw['feasible_grid_proposals'],
        distinct_feasible_unions_total=raw['distinct_feasible_unions'],incumbent_retained=raw['incumbent_retained'],
        original_payload_budget=raw['original_payload_budget'],last_gradient_incumbent_utility=raw['incumbent_utility'],
        last_gradient_selected_utility=raw['selected_utility'])


def balanced_allocate(prepared,p,hist,populations,cell_owner,query_owner,baseline,incumbent,tau):
    p=np.asarray(p,np.float64);hist=np.asarray(hist,np.float64)
    assert hist.shape==(15,len(p)) and p.ndim==1 and np.isfinite(hist).all() and np.isfinite(p).all()
    assert (hist>=0).all() and (p>=0).all() and tau in [.1,1.]
    np.testing.assert_allclose(hist.sum(1),1.,rtol=0,atol=2e-14)
    np.testing.assert_allclose(p.sum(),1.,rtol=0,atol=2e-14)
    selected=np.asarray(incumbent).copy();before,covered=coverage_value(selected,p,hist,tau);best=before
    attempts=accepted=calls=evaluations=feasible=distinct=0;history=[before]
    for _ in range(3):
        gradient=coverage_gradient(p,hist,covered,tau)
        proposed,raw=parent.allocate(prepared,gradient,populations,cell_owner,query_owner,baseline,selected)
        attempts+=1;calls+=int(raw['grid_evaluations']>0);evaluations+=raw['grid_evaluations']
        feasible+=raw['feasible_grid_proposals'];distinct+=raw['distinct_feasible_unions']
        value,new_covered=coverage_value(proposed,p,hist,tau)
        if value<=best:break
        selected=proposed;best=value;covered=new_covered;accepted+=1;history.append(value)
    assert best>=before and all(b>a for a,b in zip(history,history[1:]))
    return selected,dict(proxy_before=before,proxy_after=best,attempted_steps=attempts,accepted_steps=accepted,
        grid_calls=calls,grid_evaluations_total=evaluations,feasible_grid_proposals_total=feasible,
        distinct_feasible_unions_total=distinct,incumbent_retained=accepted==0,
        original_payload_budget=raw['original_payload_budget'],last_gradient_incumbent_utility=raw['incumbent_utility'],
        last_gradient_selected_utility=raw['selected_utility']),history


def route(fine,coarse,prepared_fine,prepared_coarse,anchor_owners,query_owner,controls,p,h,coarse_p,coarse_h,hist,price):
    pop=fine['populations'];owner=fine['cell_owner'];tree=fine['tree']
    result={a:{k:np.asarray(v).copy() if isinstance(v,np.ndarray) else v for k,v in controls[a].items()} for a in ARMS[:3]}
    base=result['bulk12_replay']['loaded_leaves'];mixed=result['mixed050_replay']['loaded_leaves']
    coarse_base=np.unique(fine['cell_parent'][base]);coarse_mixed=np.unique(fine['cell_parent'][mixed])
    for small,large in [(coarse_base,base),(coarse_mixed,mixed)]:
        np.testing.assert_array_equal(np.flatnonzero(np.isin(fine['cell_parent'],small)),np.sort(large))
    np.testing.assert_allclose(hist.mean(0),h,rtol=0,atol=2e-14)
    solver={}
    for policy in POLICIES[3:]:
        arm=policy['arm'];alpha=policy['alpha']
        if policy['kind']=='linear_coarse':
            scores=(1-alpha)*coarse_p+alpha*coarse_h
            chosen,raw=parent.allocate(prepared_coarse,scores,coarse['populations'],coarse['cell_owner'],query_owner,coarse_base,coarse_mixed)
            selected=np.flatnonzero(np.isin(fine['cell_parent'],chosen)).astype(np.int32);work=linear_stats(raw)
        elif policy['kind']=='linear_fine':
            scores=(1-alpha)*p+alpha*h
            selected,raw=parent.allocate(prepared_fine,scores,pop,owner,query_owner,base,mixed);work=linear_stats(raw)
        else:
            assert policy['kind']=='balanced_fine'
            selected,work,_=balanced_allocate(prepared_fine,p,hist,pop,owner,query_owner,base,
                result['priced_fine075_replay']['loaded_leaves'],policy['tau'])
        cover=bulk.exact_cover(tree,selected);loaded=bulk.covered_leaves(tree,cover)
        np.testing.assert_array_equal(loaded,np.sort(selected));assert len(cover)<=8
        fully=np.array([o for o in np.unique(owner[loaded]) if np.isin(np.flatnonzero(owner==o),loaded).all()],np.int32)
        anchors=int(np.isin(anchor_owners,fully).sum());payload=int(pop[loaded].sum())
        assert query_owner in fully and payload==int(tree['counts'][cover].sum())<=int(pop[base].sum())
        result[arm]=dict(marked_leaves=selected,loaded_leaves=loaded,window_nodes=cover,
            marked_anchor_count=anchors,covered_anchor_count=anchors,loaded_references=payload,
            marked_reference_count=payload,extra_reference_count=0,request_count=len(cover),
            cost_proxy=payload+price*len(cover),target_met=anchors>=12,overfetch_fallback=False,
            selected_score_mass=float(((1-alpha)*p+alpha*h)[selected].sum()),
            complete_original_owner_count=len(fully),touched_original_owner_count=len(np.unique(owner[loaded])))
        solver[arm]=work
    return result,solver
