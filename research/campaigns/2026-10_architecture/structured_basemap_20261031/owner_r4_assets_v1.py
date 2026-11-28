"""UNADMITTED authenticated P1 training-graph asset producer.

Only an admitted B numerical runner may call this module. It reads one exact
existing1M role/graph, transforms original relations under the reviewed law,
and writes reconstructible assets in its declared B scope. No neighbor search,
evaluation role, source-vector materialization or protected outcome is used.
"""
from __future__ import annotations

import os
from pathlib import Path
import time

import numpy as np

from . import p1_assets as assets
from .durable_common import ROOT,bind,checked,immutable,now,read,sync_directory


def authenticate(source,identity):
    required={'dataset','role_name','roles','source_manifest','family_closure','components','graph','edge_manifest','edge_archive'}
    if set(identity)!=required or identity['dataset'] not in ('openalex','monet') or identity['role_name']!='train_A_1000000':
        raise ValueError('Only the frozen existing1M OpenAlex/MONET roles are registered')
    roles=read(checked(identity['roles']));graph=read(checked(identity['graph']))
    closure=read(checked(identity['family_closure']));manifest=read(checked(identity['edge_manifest']))
    if source.ds!=identity['dataset'] or bind(source.role_path)!=identity['roles'] or source.roles!=roles:
        raise ValueError('Guarded reader/role identity mismatch')
    checked(identity['source_manifest'])
    if roles['source_manifest']!=identity['source_manifest'] or closure['source_manifest']!=identity['source_manifest']:
        raise ValueError('Source manifest lineage mismatch')
    if roles['dataset']!=identity['dataset'] or roles['status']!='complete' or roles['confirmation_status']!='sealed_metadata_only':
        raise ValueError('Unclosed/protected role status')
    if roles['closure']!=identity['family_closure']:
        raise ValueError('Role/family-closure lineage differs')
    if closure['status']!='complete' or closure['dataset']!=identity['dataset'] or closure['protected_outcomes_opened']:
        raise ValueError('Family closure is not the approved metadata-only record')
    if closure['components']!=identity['components']:raise ValueError('Family component binding differs')
    if graph['status']!='complete' or not graph['gate_passed'] or graph['dataset']!=identity['dataset'] or graph['actual_n']!=1000000:
        raise ValueError('Complete qualified actual1M graph required')
    training=roles['records'][identity['role_name']]
    if training['rows']!=1000000 or not training['complete_families'] or training!=graph['training_role']:
        raise ValueError('Actual graph/training-role population differs')
    if graph['roles']!=identity['roles'] or graph['source_bindings']!=source.source_bindings:
        raise ValueError('Graph/reader source identity differs')
    if manifest['graph_receipt']!=identity['graph'] or manifest['role_binding']!=training or manifest['n_nodes']!=1000000 or manifest['data_len']!=1000000:
        raise ValueError('Original edge manifest does not join the graph and support')
    if manifest['normalized_input_full_sha256']!=graph['normalized_input_sha256']:
        raise ValueError('Canonical graph input identity differs')
    role=source.role(identity['role_name'])
    components=np.load(checked(identity['components']),mmap_mode='r',allow_pickle=False)
    if components.ndim!=1 or components.dtype!=np.uint32 or len(components)!=closure['full_source_rows']:
        raise ValueError('Invalid complete family-component map')
    if len(role)!=1000000 or np.any(role.rows>=len(components)):raise ValueError('Registered selector outside family map')
    families=np.asarray(components[role.rows],np.uint32).copy()
    if len(np.unique(families))!=training['families']:raise ValueError('Observed training-family count differs')
    # Only these authorized training rows are retained from the global map.
    del components
    return role,families,manifest


def save_array(path,value):
    if value.dtype.hasobject:raise ValueError('Object arrays are forbidden')
    with Path(path).open('xb') as stream:
        np.save(stream,value,allow_pickle=False);stream.flush();os.fsync(stream.fileno())
    sync_directory(Path(path).parent)
    return dict(**bind(path),shape=list(value.shape),dtype=str(value.dtype),logical_bytes=value.nbytes)


def prepare(source,identity,output):
    """Restore, filter, build exact complements/CDFs and freeze source state.

    Original source indices need not be retained twice: sorted row indices
    are reconstructible exactly from CSR offsets when a local graph is built.
    We retain the original aligned FP32 weights as well as the finite CDF.
    The restored raw graph is retired only after its verified producer and
    retirement intent are durable; the inherited archive is never modified.
    """
    output=Path(output)
    if not output.is_absolute() or output!=output.resolve() or not output.is_relative_to(ROOT/'phase-b'):
        raise ValueError('Canonical owned B output scope required')
    if output.exists():raise FileExistsError('Asset producer must have a new identity')
    output.mkdir(parents=True)
    start=time.monotonic();role,families,manifest=authenticate(source,identity)
    timing={'authenticate_seconds':time.monotonic()-start}
    began=time.monotonic();raw=output/'restored-original-fuzzy-edges.npz'
    restored=assets.restore_graph(identity['edge_archive']['path'],raw,
        expected_archive_sha256=identity['edge_archive']['sha256'],expected_raw_sha256=manifest['graph_sha256'],
        expected_raw_bytes=manifest['graph_bytes'])
    timing['restore_seconds']=time.monotonic()-began;began=time.monotonic()
    with np.load(raw,allow_pickle=False) as original:
        if set(original.files)!={'sources','targets','weights','n_nodes'} or int(original['n_nodes'])!=1000000:
            raise ValueError('Original source-graph schema/population differs')
        if len(original['sources'])!=manifest['n_edges']:raise ValueError('Original directed edge count differs')
        a,b,w,filtered=assets.canonical_edges(original['sources'],original['targets'],original['weights'],len(role),families)
    timing['load_filter_sort_seconds']=time.monotonic()-began;began=time.monotonic()
    csr=assets.csr_from_sorted(a,b,w,len(role));timing['csr_seconds']=time.monotonic()-began;began=time.monotonic()
    union_a,union_b=assets.bidirectional_positive_union(a,b,len(role))
    complement=assets.complement_counts(families,union_a,union_b)
    union_edges=len(union_a);del union_a,union_b,a
    timing['complement_seconds']=time.monotonic()-began;began=time.monotonic()
    arrays=dict(offsets=csr['offsets'],targets=csr['targets'],row_cdf=csr['row_cdf'],row_mass=csr['row_mass'],
                original_weights=w,families=families,global_allowed_counts=complement['allowed_counts'])
    bindings={name:save_array(output/(name+'.npy'),array) for name,array in arrays.items()}
    timing['serialize_hash_seconds']=time.monotonic()-began
    producer=dict(schema='p1-training-graph-assets-v1',status='complete',created_utc=now(),identity=identity,
        canonical_input_sha256=manifest['normalized_input_full_sha256'],rows=len(role),families=complement['family_count'],
        source_filter=filtered,maximum_degree=csr['maximum_degree'],finite_cdf=csr['finite_cdf'],
        positive_union_edges=union_edges,empty_global_complement_records=complement['empty_complement_records'],
        arrays=bindings,timing=timing,elapsed_seconds=time.monotonic()-start,
        retained_logical_array_bytes=sum(array.nbytes for array in arrays.values()),
        source_law='Existing positive FP32 directed weights; self/whole-family removed; no new relation, threshold, symmetrization or renormalization for positive events. Both original directions excluded from negatives.',
        source_rows_reconstruction='np.repeat(np.arange(N,dtype=int32),np.diff(offsets)); exact sorted directed source order.',
        raw_recovery=restored,raw_recovery_disposition='Temporary owned recovery; retired after this producer and separate intent record are durable.')
    immutable(output/'complete.json',producer)
    intent=dict(status='retirement_intended',artifact=restored,producer=bind(output/'complete.json'),
        inherited_archive=identity['edge_archive'],reason='Exact original archive preserved; transformed arrays reproduce the declared events.',created_utc=now())
    immutable(output/'raw-retirement-intent.json',intent)
    # Recheck raw identity immediately before deleting only this new owned file.
    checked(dict(path=str(raw),sha256=manifest['graph_sha256']))
    raw.unlink();sync_directory(output)
    immutable(output/'raw-retirement-complete.json',dict(status='retired',intent=bind(output/'raw-retirement-intent.json'),completed_utc=now()))
    return producer


def load(producer_binding):
    """Read-only authenticated arrays; sampler construction is a later step."""
    producer=read(checked(producer_binding))
    if producer['status']!='complete' or producer['schema']!='p1-training-graph-assets-v1':
        raise ValueError('Completed exact P1 graph producer required')
    arrays={}
    for name,binding in producer['arrays'].items():
        value=np.load(checked(binding),mmap_mode='r',allow_pickle=False)
        if list(value.shape)!=binding['shape'] or str(value.dtype)!=binding['dtype'] or value.nbytes!=binding['logical_bytes']:
            raise ValueError('Graph asset shape/dtype/size changed: '+name)
        arrays[name]=value
    return producer,arrays
