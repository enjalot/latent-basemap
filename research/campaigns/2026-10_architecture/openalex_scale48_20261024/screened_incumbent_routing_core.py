"""R45: exact dyadic upper bounds for avoiding coarse incumbent construction."""
import numpy as np
from . import priced_fine_routing_core as finecore
from . import mixed_resolution_routing_core as mixedcore

Q=1<<40
utility=finecore.parent.budget.canonical_utility


def coarse_bound(scores,cell_parent,coarse_pop,coarse_owner,query_owner,remaining):
    scores=np.asarray(scores);parent=np.asarray(cell_parent);pop=np.asarray(coarse_pop);owner=np.asarray(coarse_owner)
    assert scores.dtype==np.float64 and scores.ndim==1 and 0<len(scores)<=16384
    assert np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all()
    assert parent.shape==scores.shape and parent.dtype.kind in 'iu'
    assert pop.shape==owner.shape and pop.ndim==1 and pop.dtype.kind in 'iu' and owner.dtype.kind in 'iu'
    assert (pop>0).all() and int(pop.sum())<=4000000
    pop=pop.astype(np.int64,copy=False)
    assert ((parent>=0)&(parent<len(pop))).all() and (owner==query_owner).any()
    assert isinstance(remaining,(int,np.integer)) and 0<=remaining<=int(pop[owner!=query_owner].sum())
    units=np.ceil(np.ldexp(scores,40)).astype(np.int64)
    assert int(units.sum())<=2*Q
    coarse=np.zeros(len(pop),np.int64);np.add.at(coarse,parent,units)
    mandatory=int(coarse[owner==query_owner].sum());optional=owner!=query_owner
    costs=pop[optional];values=coarse[optional]
    if remaining==0 or remaining==int(costs.sum()):
        numerator=0;denominator=1
        bound_numerator=mandatory+(int(values.sum()) if remaining else 0)
    else:
        # Float ordering only picks a price. Every nonnegative rational price
        # gives a valid weak-duality bound, including a nonoptimal pivot.
        ratios=values.astype(np.float64)/costs
        order=np.lexsort((np.arange(len(costs)),-ratios))
        pivot=int(order[np.searchsorted(np.cumsum(costs[order]),remaining,side='left')])
        numerator=int(values[pivot]);denominator=int(costs[pivot])
        residual=np.maximum(values*denominator-numerator*costs,0)
        assert int(values.sum())*denominator<=np.iinfo(np.int64).max
        bound_numerator=mandatory*denominator+numerator*int(remaining)+int(residual.sum())
    # Original canonical utility adds positive FP64 values sequentially.
    # gamma_n <= n*2^-52 and exact score mass <=2, so ceil(n/2048)
    # units of 2^-40 bounds its upward rounding error.
    slack=(len(scores)+2047)//2048
    return dict(numerator=int(bound_numerator+slack*denominator),denominator=int(denominator*Q),
        price_numerator=numerator,price_denominator=denominator,rounding_slack_units=slack,
        total_rounded_units=int(units.sum()),remaining_payload=int(remaining))


def strictly_exceeds(value,bound):
    assert np.isfinite(value) and value>=0
    assert bound['numerator']>=0 and bound['denominator']>0
    numerator,denominator=float(value).as_integer_ratio()
    return numerator*bound['denominator']>denominator*bound['numerator']


def reconstruct_bulk(x,row):
    owner=int(x['owners'][row]);anchor_owners=x['training_owner'][x['anchors'][row]]
    original,_=finecore.bulk.mark(anchor_owners,owner,x['original_populations'],12)
    coarse=np.flatnonzero(np.isin(x['coarse']['cell_owner'],original)).astype(np.int32)
    fine=np.flatnonzero(np.isin(x['fine']['cell_owner'],original)).astype(np.int32)
    return owner,anchor_owners,coarse,fine


def coarse_incumbent(x,row,owner,baseline):
    coarse=x['coarse'];p,h,_=finecore.source_context(coarse,x['anchors'][row],x['training_owner'],
        coarse['cell_owner'],coarse['populations'])
    scores=.5*p+.5*h
    quadrant,_=finecore.parent.allocate_quadrants(scores,coarse['populations'],coarse['cell_owner'],owner,baseline)
    mixed,_=mixedcore.allocate(x['prepared_mixed'],scores,coarse['populations'],coarse['cell_owner'],owner,
        baseline,quadrant,256,'mixed')
    return np.flatnonzero(np.isin(x['fine']['cell_parent'],mixed)).astype(np.int32)


def finish(x,selected,scores,query_owner,anchor_owners):
    fine=x['fine'];pop=fine['populations'];owner=fine['cell_owner'];tree=fine['tree']
    cover=finecore.bulk.exact_cover(tree,selected);loaded=finecore.bulk.covered_leaves(tree,cover)
    np.testing.assert_array_equal(loaded,np.sort(selected));assert len(cover)<=8
    fully=np.array([o for o in np.unique(owner[loaded]) if np.isin(np.flatnonzero(owner==o),loaded).all()],np.int32)
    count=int(np.isin(anchor_owners,fully).sum());payload=int(pop[loaded].sum())
    assert query_owner in fully and payload==int(tree['counts'][cover].sum())
    return dict(marked_leaves=selected,loaded_leaves=loaded,window_nodes=cover,
        marked_anchor_count=count,covered_anchor_count=count,loaded_references=payload,
        marked_reference_count=payload,extra_reference_count=0,request_count=len(cover),
        cost_proxy=payload+x['c']['count']/512*len(cover),target_met=count>=12,overfetch_fallback=False,
        selected_score_mass=float(scores[selected].sum()),complete_original_owner_count=len(fully),
        touched_original_owner_count=len(np.unique(owner[loaded])))


def pipeline(x,row,screened):
    owner,anchor_owners,coarse_base,base=reconstruct_bulk(x,row)
    fine=x['fine'];pop=fine['populations'];cell_owner=fine['cell_owner']
    p,h,_=finecore.source_context(fine,x['anchors'][row],x['training_owner'],cell_owner,pop)
    scores=.25*p+.75*h;mandatory=np.flatnonzero(cell_owner==owner).astype(np.int32)
    total=int(pop[base].sum());remaining=total-int(pop[mandatory].sum());bound=None
    if not screened:
        incumbent=coarse_incumbent(x,row,owner,coarse_base)
        selected,_=finecore.allocate(x['prepared_fine'],scores,pop,cell_owner,owner,base,incumbent)
        branch='full_pipeline'
    elif remaining==0:
        selected=mandatory;branch='mandatory_only'
    else:
        proposed,work=finecore.allocate(x['prepared_fine'],scores,pop,cell_owner,owner,base,mandatory)
        bound=coarse_bound(scores,fine['cell_parent'],x['coarse']['populations'],x['coarse']['cell_owner'],owner,remaining)
        if strictly_exceeds(work['selected_utility'],bound):selected=proposed;branch='certified_screen'
        else:
            incumbent=coarse_incumbent(x,row,owner,coarse_base)
            selected=proposed if work['selected_utility']>utility(incumbent,scores) else incumbent
            branch='fallback'
    result=finish(x,selected,scores,owner,anchor_owners)
    assert result['loaded_references']<=total
    return result,dict(branch=branch,remaining_payload=remaining,bound=bound)
