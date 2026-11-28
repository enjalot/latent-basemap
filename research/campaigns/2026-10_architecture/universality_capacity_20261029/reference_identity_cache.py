"""Private identity caches for unchanged exact-rank and metric bytecode.

Only operations on an owned, immutable reference-ID array are memoized.
Coordinate distances, tree construction, truth checks, masks and score arithmetic
execute the original function code. No NumPy or imported module is patched.
"""
import types
import numpy as np
from experiments.benchmark_20261019 import metrics,map_rank_tree,truth
from . import window_population_partition_score_v2 as original


def clone(function,**globals_override):
    namespace=dict(function.__globals__);namespace.update(globals_override)
    result=types.FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)
    result.__kwdefaults__=dict(function.__kwdefaults__ or {})
    assert result.__code__ is function.__code__
    return result


class IdentityNumpy:
    def __init__(self,ids):
        raw=np.asarray(ids)
        if raw.dtype.kind not in 'iu':raise TypeError('Stable IDs must be integers')
        self.ids=np.array(raw,dtype=np.int64,copy=True)
        if self.ids.ndim!=1:raise ValueError('Reference IDs must be one-dimensional')
        self.order=np.argsort(self.ids,kind='stable');self.sorted_ids=self.ids[self.order]
        if len(self.ids)>1 and not np.all(self.sorted_ids[1:]>self.sorted_ids[:-1]):raise ValueError('Reference stable IDs must be unique')
        for a in (self.ids,self.order,self.sorted_ids):a.flags.writeable=False
        self.set_hash=truth.array_sha256(self.sorted_ids)
        self.hits=dict(unique=0,sort=0,argsort=0,set_hash=0)
    def __getattr__(self,name):return getattr(np,name)
    def unique(self,a,*args,**kwargs):
        if a is self.ids and not args and not kwargs:
            self.hits['unique']+=1;return self.sorted_ids
        return np.unique(a,*args,**kwargs)
    def sort(self,a,*args,**kwargs):
        if a is self.ids and not args and not kwargs:
            self.hits['sort']+=1;return self.sorted_ids
        return np.sort(a,*args,**kwargs)
    def argsort(self,a,*args,**kwargs):
        if a is self.ids and not args and kwargs=={'kind':'stable'}:
            self.hits['argsort']+=1;return self.order
        return np.argsort(a,*args,**kwargs)
    def array_sha256(self,a):
        if a is self.sorted_ids:
            self.hits['set_hash']+=1;return self.set_hash
        return truth.array_sha256(a)


def partitioned_score(qm,rm,qi,ri,tr,qo,ro,restricted):
    assert restricted,'This execution is qualified only for fixed-owner restricted ranks'
    cache=IdentityNumpy(ri)
    validate=clone(metrics._validate_truth,np=cache,array_sha256=cache.array_sha256)
    rank=clone(map_rank_tree.exact_map_rank_tree,np=cache,_validate_truth=validate,array_sha256=cache.array_sha256)
    score=clone(metrics.score_exact,np=cache,_validate_truth=validate,array_sha256=cache.array_sha256)
    assembly=clone(original.partitioned_score,metrics=types.SimpleNamespace(score_exact=score),map_rank_tree=types.SimpleNamespace(exact_map_rank_tree=rank))
    value=assembly(qm,rm,qi,cache.ids,tr,qo,ro,True)
    assert cache.hits['unique'] and cache.hits['argsort'] and cache.hits['set_hash']
    value['reference_identity_cache']=dict(hits=cache.hits,owned_ids_immutable=True,original_function_bytecode=True,
        policy='One unique/stable sort and reference-set hash per complete scoring call; cache hits require exact object identity, never just length or assumed role.')
    return value
