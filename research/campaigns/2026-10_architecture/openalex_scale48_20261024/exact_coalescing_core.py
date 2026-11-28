"""Exact minimum-request ancestor covers under an integer point ceiling."""
import numpy as np

POLICIES=[dict(arm='coalesce_slack025',slack_fraction=.25),
          dict(arm='coalesce_slack050',slack_fraction=.5),
          dict(arm='coalesce_slack100',slack_fraction=1.)]


def frontier(tree, cover):
    cover=np.asarray(cover)
    assert cover.ndim==1 and np.issubdtype(cover.dtype,np.integer)
    assert 0<len(cover)<=8 and len(np.unique(cover))==len(cover)
    assert ((cover>=0)&(cover<len(tree['parent']))).all()
    ordered=cover[np.argsort(tree['tin'][cover],kind='stable')]
    assert (tree['tout'][ordered[:-1]]<=tree['tin'][ordered[1:]]).all()
    selected=set(map(int,cover));closure=set(selected)
    for node in cover:
        parent=int(tree['parent'][node])
        while parent>=0 and parent not in closure:
            closure.add(parent);parent=int(tree['parent'][parent])
    states={};combinations=0;cap=len(cover)
    for node in sorted(closure,key=lambda n:int(tree['tin'][n]),reverse=True):
        best={1:(int(tree['counts'][node]),(node,))}
        if node not in selected:
            joined={0:(0,())}
            for child in tree['nodes'][node]['children']:
                if child not in closure:continue
                next_joined={}
                for ka,(pa,ca) in joined.items():
                    for kb,(pb,cb) in states[child].items():
                        k=ka+kb
                        if k>cap:continue
                        combinations+=1;candidate=(pa+pb,tuple(sorted(ca+cb)))
                        if k not in next_joined or candidate<next_joined[k]:next_joined[k]=candidate
                joined=next_joined
            for k,candidate in joined.items():
                assert k>0
                if k not in best or candidate<best[k]:best[k]=candidate
        states[node]=best
    result=states[int(tree['root'])]
    original_payload=int(tree['counts'][cover].sum())
    assert any(k<=len(cover) and value[0]<=original_payload for k,value in result.items())
    assert all(value[0]>=original_payload for value in result.values())
    return result,dict(ancestor_nodes_visited=len(closure),frontier_states=sum(map(len,states.values())),
                       child_state_combinations=combinations,original_payload=original_payload,original_requests=len(cover))


def select(points, original_payload, bulk_payload, fraction):
    assert fraction in [.25,.5,1.] and isinstance(original_payload,(int,np.integer))
    assert isinstance(bulk_payload,(int,np.integer)) and 0<original_payload<=bulk_payload
    # These exact binary fractions avoid rounding at the integer budget boundary.
    denominator={.25:4,.5:2,1.:1}[fraction]
    ceiling=original_payload+(bulk_payload-original_payload)//denominator
    feasible=[(k,payload,cover) for k,(payload,cover) in points.items() if payload<=ceiling]
    assert feasible
    requests,payload,cover=min(feasible)
    return np.asarray(cover,np.int32),dict(request_count=requests,loaded_references=payload,
                                          payload_ceiling=ceiling,unused_ceiling=ceiling-payload)


def coalesce(tree, cover, bulk_payload):
    points,work=frontier(tree,cover)
    results={p['arm']:select(points,work['original_payload'],bulk_payload,p['slack_fraction']) for p in POLICIES}
    counts=[v[1]['request_count'] for v in results.values()]
    assert counts==sorted(counts,reverse=True) and max(counts)<=len(cover)
    return results,points,work
