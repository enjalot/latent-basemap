"""Reference-only PageRank sweep hierarchy with the existing loss allocation."""
import numpy as np
from .pagerank_windows_core import choose_split
from .adaptive_reference_core import reference_prefix, restrict_prefix, pack_cell, recall, allocate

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
        labels, split = choose_split(neighbors, rule)
        accepted = labels is not None
        node.update(split_accepted=accepted, pagerank_sweep=split)
        if not accepted:
            return ix
        node.update(cut=split['selected']['cut'], split_diagnostics=split['selected']['coverage'])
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

