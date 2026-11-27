"""Explicit public-only source roles across the inherited benchmark matrix."""
from .common import *
import numpy as np
from experiments.benchmark_20261019 import truth_roles
from experiments.benchmark_20261019.schema import validate_manifest

ALLOWED={'train_512k','train_2m','train_4m','dev_queries','ref_heldout','proj_1m','proj_4m','proj_8m'}


class Source:
    def __init__(self,dataset):
        records=read(ROOT/'reports/benchmark-matrix-initial-v1.json')['conditions']
        self.record=next(r for r in records if r['dataset']==dataset)
        self.path=Path(self.record['role_manifest']['path'])
        assert bind(self.path)==self.record['role_manifest']
        self.manifest=read(self.path);validate_manifest(self.manifest,require_verified=True)
        self.store,self.binding,_=truth_roles._open_verified_source_store(self.path,self.manifest['source'])
        self.loaded={}

    def arrays(self,role):
        if role not in ALLOWED:raise ValueError('Role not admitted for this public campaign: '+role)
        if role not in self.loaded:self.loaded[role]=truth_roles._role_arrays(self.path,self.manifest,role)
        return self.loaded[role]

    def vectors(self,role,selection=slice(None),normalize=False):
        rows=np.atleast_1d(self.arrays(role)[0][selection])
        x=truth_roles.IndexedEmbeddingRole(self.store,rows)[:]
        if normalize:
            norms=np.linalg.norm(x,axis=1,keepdims=True)
            assert np.isfinite(norms).all() and (norms>0).all()
            x/=norms
        return x

    def close(self):self.store.close()


class ReferenceView:
    def __init__(self,source,role,count):
        self.source,self.role,self.count=source,role,count
        assert count<=len(source.arrays(role)[0])
        self.shape=(count,source.store.shape[1]);self.ndim=2;self.dtype=np.dtype('float32')

    def __len__(self):return self.count

    def __getitem__(self,key):
        if isinstance(key,slice):
            start,stop,step=key.indices(self.count);key=np.arange(start,stop,step)
        else:
            key=np.asarray(key);assert (key>=0).all() and (key<self.count).all()
        return self.source.vectors(self.role,key,normalize=True)
