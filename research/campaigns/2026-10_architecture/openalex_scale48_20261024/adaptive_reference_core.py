"""Reference-only tree proposals and quantized additive loading allocation."""
import numpy as np
from experiments.openalex_windows_20261024.atlas_partition_v2 import graph,metis
from experiments.openalex_windows_20261024.slot_swap import topology
from experiments.openalex_windows_20261024.adaptive_defect_core import point_scores
from experiments.openalex_windows_20261024.joint_adaptive_core import diagnostics


def reference_prefix(rows,indices,n):
    keep=rows<n;selected=np.flatnonzero(keep);mapping=np.full(len(rows),-1,np.int32)
    mapping[selected]=np.arange(len(selected));near=indices[selected];allowed=keep[near]
    width=int(allowed.sum(axis=1).min());assert width>=16
    order=np.argsort(~allowed,axis=1,kind='stable')[:,:width]
    result=mapping[np.take_along_axis(near,order,axis=1)]
    np.testing.assert_array_equal(result[:,0],np.arange(len(selected)))
    assert (result>=0).all() and not (result[:,1:]==np.arange(len(selected))[:,None]).any()
    return rows[selected],result


def restrict_prefix(indices,labels,side):
    take=np.flatnonzero(labels==side);mapping=np.full(len(labels),-1,np.int32);mapping[take]=np.arange(len(take))
    near=indices[take];allowed=labels[near]==side;width=int(allowed.sum(axis=1).min());assert width>=16
    order=np.argsort(~allowed,axis=1,kind='stable')[:,:width]
    result=mapping[np.take_along_axis(near,order,axis=1)]
    np.testing.assert_array_equal(result[:,0],np.arange(len(take)))
    return take,result


def pack_cell(points,lo,hi):
    z=np.asarray(points,np.float64);mid=(z.min(axis=0)+z.max(axis=0))/2;center=(lo+hi)/2
    scale=float(np.min(.98*(hi-lo)/np.maximum(np.ptp(z,axis=0),1e-8)))
    value=center+(z-mid)*scale
    assert np.isfinite(value).all() and np.all((value>=lo)&(value<hi))
    return value


def recall(points,source):
    indptr,indices,weight,*_=topology(points,source)
    return point_scores(source,indptr,indices,weight)


def proposals(world,indices,lo,hi,rule,seed):
    """All costs use references only; source positives stay the original parent15."""
    n=len(world);source=indices[:,1:16];nodes=[]
    def descend(rows,neighbors,lower,upper,depth):
        ix=len(nodes);value=world[rows].copy() if depth==0 else pack_cell(world[rows],lower,upper)
        mapping=np.full(n,-1,np.int32);mapping[rows]=np.arange(len(rows));positive=mapping[source[rows]]
        score=recall(value,positive)
        node=dict(rows=rows,coordinates=value,source_recall=score,lower=lower,upper=upper,
            depth=depth,population=len(rows),score_sum=float(score.sum()),children=None,
            source15_retained_fraction=float((positive>=0).mean()),prefix_width=neighbors.shape[1])
        nodes.append(node)
        if depth>=rule['max_depth'] or len(rows)<2*rule['minimum']:return ix
        try:
            labels,cut=metis(graph(neighbors[:,1:16]),2,seed=seed+ix)
        except AssertionError:
            # The qualified adapter rejects a degenerate one-part result or
            # inconsistent cut receipt. Preserve this node as an unsplit leaf.
            node.update(split_accepted=False,split_rejection='METIS two-part/cut validation failed; parent retained unchanged.')
            return ix
        accepted,detail=diagnostics(neighbors,labels,minimum=rule['minimum'],retention=rule['retention'],tail=rule['tail'])
        node.update(split_accepted=accepted,cut=cut,split_diagnostics=detail)
        if not accepted:return ix
        axis=int(np.argmax(upper-lower))
        if world[rows[labels==0],axis].mean()>world[rows[labels==1],axis].mean():labels=1-labels
        threshold=float(lower[axis]+(labels==0).mean()*(upper[axis]-lower[axis]));children=[]
        for side in range(2):
            take,child_neighbors=restrict_prefix(neighbors,labels,side)
            child_lo,child_hi=lower.copy(),upper.copy()
            if side==0:child_hi[axis]=threshold
            else:child_lo[axis]=threshold
            children.append(descend(rows[take],child_neighbors,child_lo,child_hi,depth+1))
        node.update(children=children,axis=axis,threshold=threshold)
        return ix
    descend(np.arange(n,dtype=np.int32),indices,np.asarray(lo,np.float64),np.asarray(hi,np.float64),0)
    def cuts(i):
        result=[[i]];children=nodes[i]['children']
        if children:
            result += [a+b for a in cuts(children[0]) for b in cuts(children[1])]
        return result
    options=[]
    for leaves in cuts(0):
        score=sum(nodes[j]['score_sum'] for j in leaves)
        loss=max(0.,nodes[0]['score_sum']-score)
        benefit=n*n-sum(nodes[j]['population']**2 for j in leaves)
        assert benefit>=0
        options.append(dict(leaves=leaves,loss_sum=loss,score_sum=score,loading_benefit_sum=benefit,
            source15_retained_fraction=sum(nodes[j]['source15_retained_fraction']*nodes[j]['population'] for j in leaves)/n))
    assert options[0]['loss_sum']==options[0]['loading_benefit_sum']==0
    return nodes,options


def allocate(records,n,budget,quantum=1e-6):
    """Exact multiple-choice knapsack on conservatively rounded loss units."""
    capacity=int(np.floor(budget/quantum+1e-9));negative=np.iinfo(np.int64).min//4
    dp=np.full(capacity+1,negative,np.int64);dp[0]=0;history=[];units=[]
    for record in records:
        options=record['options'];cost=np.array([int(np.ceil(o['loss_sum']/n/quantum-1e-10)) for o in options],np.int64)
        cost=np.maximum(cost,0);new=np.full_like(dp,negative);choice=np.full(len(dp),-1,np.int16)
        for j,(c,o) in enumerate(zip(cost,options)):
            if c>capacity:continue
            gain=o['loading_benefit_sum'];valid=dp[:len(dp)-c]!=negative
            candidate=dp[:len(dp)-c]+gain;better=valid&(candidate>new[c:])
            new[c:][better]=candidate[better];choice[c:][better]=j
        assert new[0]>=0;dp=new;history.append(choice);units.append(cost)
    state=int(np.argmax(dp));used_units=state;best=int(dp[state]);selected=[]
    for i in range(len(records)-1,-1,-1):
        j=int(history[i][state]);assert j>=0;selected.append(j);state-=int(units[i][j])
    assert state==0;selected.reverse()
    loss=sum(r['options'][j]['loss_sum'] for r,j in zip(records,selected))/n
    gain=sum(r['options'][j]['loading_benefit_sum'] for r,j in zip(records,selected))
    assert loss<=used_units*quantum+1e-14 and used_units*quantum<=budget+1e-14 and gain==best
    return dict(choices=selected,loss_budget=budget,positive_loss_spent=loss,rounded_units_spent=used_units,
        quantum=quantum,loading_reduction=best/n,algorithm='Exact multiple-choice knapsack over every depth-limited tree cut; positive root losses rounded upward. Gains do not subsidize losses in other original owners.')
