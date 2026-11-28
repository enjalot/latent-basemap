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

def register():
    previous = read(RANK/'reports/research-cohort-registry-v1.json')
    out = {}
    for dataset in DATASETS:
        cohort = next(c for c in previous if c['dataset'] == dataset)
        oldspec = read(RANK/'specs'/f'{dataset}-2000000-control-v1.json')
        c = {key: bind(oldspec[key]) for key in ('parent_fit','parent_review','parent_spec')}
        c.update({key:cohort[key] for key in ('role_manifest','role_audit','cohorts','query_roles')})
        for key in ('parent_fit','parent_review','parent_spec','role_manifest','role_audit'):
            assert bind(c[key]['path']) == c[key]
        fit = read(c['parent_fit']['path']); review = read(c['parent_review']['path'])
        assert fit['status'] == 'complete' and review['status'] == 'passed'
        assert fit['binding']['recipe']['recipe_id'] == 'parametric-umap-image-map-champion-bs16k-v1'
        assert fit['binding']['train_rows'] == 2000000
        assert fit['binding']['role_manifest_sha256'] == c['role_manifest']['sha256']
        out[dataset] = c
    immutable(ROOT/'registrations/source-catalog-v1.json', out)

def preflight():
    register()
    results = {}
    for dataset in DATASETS:
        source = Source(dataset); c = source.record
        fit = read(c['parent_fit']['path']); base = read(c['parent_spec']['path'])
        assert sha(fit['model_path']) == fit['model_sha256']
        assert sha(base['edges_path']) == fit['binding']['edges_sha256']
        gather_path = Path(base.get('gather_receipt_path', Path(base['edges_path']).parent.parent/'materialized/gather_receipt.json'))
        gather = read(gather_path)
        assert gather['status'] == 'complete'
        assert sha(gather['output']['path']) == gather['output']['sha256']
        # Retain only actual prefix support, in original allowed train order.
        # Normalization is exactly the common model's post-fp16 FP32 norm.
        x = source.vectors('train_2m', slice(0,262144), normalize=True)
        sample = np.linspace(0,262143,256,dtype=np.int64)
        old = np.load(gather['output']['path'], mmap_mode='r')
        y = np.array(old[sample], dtype=np.float32, copy=True)
        y /= np.linalg.norm(y, axis=1, keepdims=True)
        np.testing.assert_array_equal(x[sample], y)
        dp = ROOT/'data'/dataset; dp.mkdir(exist_ok=True)
        xp = dp/'train-prefix262144.f32.npy'
        assert not xp.exists()
        np.save(xp, x, allow_pickle=False)
        q = source.vectors('dev_queries', normalize=True)
        np.save(dp/'dev_queries.f32.npy', q, allow_pickle=False)
        groups_record = c['query_roles']['dev_queries']['groups']
        assert bind(groups_record['path']) == groups_record
        groups = np.load(groups_record['path'], allow_pickle=False)
        unique = np.unique(groups)
        ordered = sorted(unique.tolist(), key=lambda v:hashlib.sha256(f'tile-zoom-20261022:{v}'.encode()).digest())
        screen = np.flatnonzero(np.isin(groups, ordered[:1024])).astype(np.int64)
        np.save(dp/'screen-query-rows.npy', screen, allow_pickle=False)
        roles = {}
        for role in sorted(ALLOWED):
            rows, ids, rp, ip = source.arrays(role)
            assert len(np.unique(ids)) == len(ids)
            roles[role] = dict(rows=len(rows), selector=bind(rp), stable_ids=bind(ip))
        qi = source.arrays('dev_queries')[1]
        train = source.arrays('train_2m')[1]; proj = source.arrays('proj_8m')[1]
        assert len(train)==2000000 and len(proj)==8000000 and len(qi)==4096
        assert np.intersect1d(train,proj,assume_unique=True).size == 0
        assert not np.isin(qi,train).any() and not np.isin(qi,proj).any()
        assert not np.isin(qi,source.arrays('ref_heldout')[1]).any()
        results[dataset] = dict(status='passed', roles=roles, source_store=source.store_binding,
            parent_model=bind(fit['model_path']), edges=bind(base['edges_path']),
            gather=bind(gather_path), normalized_prefix=bind(xp), exact_gather_witnesses=len(sample),
            screen_queries=len(screen), screen_families=1024, full_query_families=len(unique),
            test_roles_opened=False, protected_roles_opened=False)
        source.close()
        print(dataset, 'source preflight passed', flush=True)
    write(ROOT/'reports/source-preflight-v1.json', dict(status='passed', datasets=results, completed_utc=now()))

if __name__ == '__main__':
    preflight()
