"""Per-query source-utility gain per additional hierarchy request.

The two operating points are already frozen. No retrieval outcome enters the
decision, and exact row composition preserves their deterministic scores.
"""
import numpy as np

POLICIES=[dict(arm='halving_mass095',kind='control',parent=0,eligible=False),
    dict(arm='halving_mass098',kind='control',parent=1,eligible=False),
    *[dict(arm=f'lambda{int(round(value*1000)):03d}',kind='rate_distortion',penalty=value,eligible=True)
      for value in [.004,.008,.012,.016]]]
ARMS=[p['arm'] for p in POLICIES]
SOURCE_ARMS=[p['arm'] for p in POLICIES if p['eligible']]
TARGETS={a:12 for a in ARMS}
PARENTS=ARMS[:2]
SHARED_SCORE_FIELDS=['truth_offsets','truth_ids','truth_weights','requested_budget','full_reference_count_after_self_exclusion']
RAGGED_SCORE_FIELDS=['rank_strictly_closer','rank_tie_count']


def choose(policy,utility95,utility98,requests95,requests98):
    u0,u1=np.asarray(utility95,np.float64),np.asarray(utility98,np.float64)
    r0,r1=np.asarray(requests95),np.asarray(requests98)
    assert u0.ndim==1 and u0.shape==u1.shape==r0.shape==r1.shape
    assert np.isfinite(u0).all() and np.isfinite(u1).all()
    assert np.issubdtype(r0.dtype,np.integer) and np.issubdtype(r1.dtype,np.integer)
    assert (r0>=0).all() and (r1>=r0).all() and (u1>=u0).all()
    if policy['kind']=='control':return np.full(len(u0),bool(policy['parent']),bool)
    penalty=policy['penalty'];assert np.isfinite(penalty) and penalty>=0
    # The literal FP64 gain comparison is the policy, including its rounding.
    # Equal utility at equal cost and every exact tie choose the95% window.
    return (u1-u0)>np.float64(penalty)*(r1-r0)


def splice_dense(first,second,choice):
    a,b,c=np.asarray(first),np.asarray(second),np.asarray(choice)
    assert c.dtype==bool and c.ndim==1 and a.shape==b.shape and a.shape[0]==len(c) and a.dtype==b.dtype
    return np.where(c.reshape((len(c),)+(1,)*(a.ndim-1)),b,a)


def splice_ragged(first,first_offsets,second,second_offsets,choice):
    a,b=np.asarray(first),np.asarray(second);oa,ob=np.asarray(first_offsets),np.asarray(second_offsets);c=np.asarray(choice)
    assert c.dtype==bool and c.ndim==1 and oa.shape==ob.shape==(len(c)+1,)
    assert np.issubdtype(oa.dtype,np.integer) and np.issubdtype(ob.dtype,np.integer)
    assert oa[0]==ob[0]==0 and oa[-1]==len(a) and ob[-1]==len(b)
    assert (np.diff(oa)>=0).all() and (np.diff(ob)>=0).all() and a.dtype==b.dtype and a.ndim==b.ndim==1
    lengths=np.where(c,np.diff(ob),np.diff(oa));offsets=np.r_[0,np.cumsum(lengths)].astype(np.int64)
    out=np.empty(int(offsets[-1]),a.dtype)
    for row,high in enumerate(c):
        source,old=(b,ob) if high else (a,oa)
        out[offsets[row]:offsets[row+1]]=source[old[row]:old[row+1]]
    return out,offsets


def splice_scores(first,second,choice):
    assert first.keys()==second.keys()
    for key in SHARED_SCORE_FIELDS:np.testing.assert_array_equal(first[key],second[key])
    offsets=np.asarray(first['truth_offsets']);c=np.asarray(choice)
    assert offsets.shape==(len(c)+1,)
    flat=np.repeat(c,np.diff(offsets));out={}
    for key in first:
        if key in SHARED_SCORE_FIELDS:out[key]=np.asarray(first[key])
        elif key in RAGGED_SCORE_FIELDS:out[key]=splice_dense(first[key],second[key],flat)
        else:out[key]=splice_dense(first[key],second[key],c)
    return out


def splice_routes(first,second,choice):
    assert first.keys()==second.keys();out={}
    for key in first:
        if key not in ['window_node_ids','window_node_offsets']:out[key]=splice_dense(first[key],second[key],choice)
    out['window_node_ids'],out['window_node_offsets']=splice_ragged(first['window_node_ids'],first['window_node_offsets'],second['window_node_ids'],second['window_node_offsets'],choice)
    return out
