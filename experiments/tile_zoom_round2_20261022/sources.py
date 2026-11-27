"""Explicit public-role access; no test role reader or all-cache iteration."""
from __future__ import annotations
import hashlib
import sys
import numpy as np
from .common import *
from experiments.benchmark_20261019 import truth_roles
from experiments.benchmark_20261019.schema import validate_manifest

ALLOWED = {'train_2m', 'dev_queries', 'ref_heldout', 'proj_8m'}
DATASETS = ('openalex-denseon', 'monet-dino-pca768')

def catalog():
    return read(ROOT/'registrations/source-catalog-v1.json')

class Source:
    def __init__(self, dataset):
        c = catalog()[dataset]
        self.record = c
        self.manifest_path = Path(c['role_manifest']['path'])
        assert bind(self.manifest_path) == c['role_manifest']
        self.manifest = read(self.manifest_path)
        validate_manifest(self.manifest, require_verified=True)
        self.store, self.store_binding, _ = truth_roles._open_verified_source_store(
            self.manifest_path, self.manifest['source'])
        self.loaded = {}

    def arrays(self, role):
        if role not in ALLOWED:
            raise ValueError(f'Role is not authorized in tile study: {role}')
        if role not in self.loaded:
            self.loaded[role] = truth_roles._role_arrays(self.manifest_path, self.manifest, role)
        return self.loaded[role]

    def vectors(self, role, selection=slice(None), normalize=False):
        rows = self.arrays(role)[0][selection]
        x = truth_roles.IndexedEmbeddingRole(self.store, np.atleast_1d(rows))[:]
        if normalize:
            norms = np.linalg.norm(x, axis=1, keepdims=True)
            assert np.isfinite(norms).all() and (norms > 0).all()
            x /= norms
        return x

    def close(self):
        self.store.close()
