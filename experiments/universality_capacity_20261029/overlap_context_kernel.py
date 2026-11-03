"""Fixed-chart membership, placement and exact full-population rank assembly."""
import numpy as np
from . import native_support_fast as fast,hierarchy_math as geometry,anchor_dimension_kernel as arrival
from . import overlap_ranking as ranking,window_population_partition_score_v2 as exact
from .hierarchy_score_ids_v3 import canonical_subtruth
from experiments.universality_capacity_20261028 import profiles


def member_rows(contexts,owners,chart):
    return np.flatnonzero(np.asarray(contexts,bool)[int(chart),np.asarray(owners,np.int64)])


def candidates(ids,chart):
    order=np.argsort(ids,kind='stable');assert len(order)>=143
    return np.random.default_rng(271030+int(chart)).permutation(order)[:143][None,:]


def place(x,ids,query,query_ids,root,local,chart,a,b):
    nn,dd=fast.nearest(np.ascontiguousarray(query),x,np.ascontiguousarray(query_ids),ids)
    out=dict(root_anchor=geometry.interpolation(root,nn,dd))
    if local is not None:
        out['bary']=geometry.interpolation(local,nn,dd)
        out['attraction'],out['stats']=arrival.place(local,nn,dd,np.zeros(len(query),np.uint8),candidates(ids,chart),a,b,0.)
    return out


def chart_score(query_coordinates,reference_coordinates,qi,ri,tr,qo,ro,contexts):
    """Coordinates keyed by chart; no raw cross-chart distance is computed."""
    result={};filled=np.zeros(len(qi),bool)
    for chart in np.unique(qo):
        ix=np.flatnonzero(qo==chart);sub=canonical_subtruth(tr,ix,qi[ix])
        qm=np.asarray(query_coordinates[int(chart)])[ix];rm=np.asarray(reference_coordinates[int(chart)])
        masks=np.broadcast_to(contexts[int(chart)],(len(ix),len(contexts)))
        value=ranking.union_score(qm,rm,qi[ix],ri,sub,masks,ro)
        flat=np.concatenate([np.arange(tr['offsets'][i],tr['offsets'][i+1]) for i in ix])
        for key,arr in value.items():
            if not isinstance(arr,np.ndarray):
                if key not in result:result[key]=arr
            elif key=='truth_offsets':result[key]=np.asarray(tr['offsets']).copy()
            elif key in exact.GLOBAL_ARRAYS:
                if key in result:assert np.array_equal(result[key],arr),key
                else:result[key]=arr.copy()
            elif key in profiles.FLAT:
                if key not in result:result[key]=np.empty((len(tr['ids']),*arr.shape[1:]),arr.dtype)
                result[key][flat]=arr
            else:
                assert arr.ndim and len(arr)==len(ix),(key,arr.shape)
                if key not in result:result[key]=np.empty((len(qi),*arr.shape[1:]),arr.dtype)
                result[key][ix]=arr
        assert not filled[ix].any();filled[ix]=True
    assert filled.all()
    for key in ('ids','weights'):assert np.array_equal(result['truth_'+key],tr[key]),key
    result['map_rank_backend']='qualified same-chart masked exact rank assembly; full population and source denominator retained'
    return result
