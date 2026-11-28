"""UNADMITTED existing MONET A1M graph adapter for P4 binary events.

No new graph search. The supervised caller owns source/role authentication,
cost admission and the complete phase barrier before importing this module.
"""
from pathlib import Path
import time
import numpy as np

from .durable_common import ROOT,bind,checked,immutable,read,now,sync_directory
from .p1_assets import restore_graph
from .p1_source_assets_v1 import save_array


POLICY=dict(identity='p4-original-positive-nonself-directed-neighbors-v1',
    weights='Require finite strictly positive original FP32 weights. Preserve them byte-exact for lineage/exposure, but draw uniformly among unique outgoing neighbors and use binary target1.',
    self_relations='Remove identical support-row/canonical-ID positive edges and report their count/mass.',
    families='Retain all nonself same-family positive relations. Negative law excludes only identical canonical ID, not graph neighbors/families.',
    duplicates='Reject duplicate original directed entries before filtering; no silent merge or multiplicity change.',
    population='Exact existing MONET train_A_1000000, all eligible original neighbors, at least999000 positive-degree anchors; publish complete zero-degree IDs.')


def canonical_graph(sources,targets,weights,ordered_ids,families):
    sources=np.asarray(sources);targets=np.asarray(targets);weights=np.asarray(weights)
    ordered_ids=np.asarray(ordered_ids);families=np.asarray(families);n=len(ordered_ids)
    if (ordered_ids.ndim!=1 or ordered_ids.dtype!=np.int64 or n<2 or n>2**32 or
        np.any(ordered_ids<0) or len(np.unique(ordered_ids))!=n):
        raise ValueError('Unique nonnegative int64 canonical support IDs required')
    if families.ndim!=1 or families.dtype!=np.uint32 or len(families)!=n:
        raise ValueError('Exact aligned uint32 source families required')
    if (sources.ndim!=1 or targets.ndim!=1 or weights.ndim!=1 or
        len(sources)!=len(targets) or len(sources)!=len(weights) or not len(sources) or
        sources.dtype.kind not in 'iu' or targets.dtype.kind not in 'iu' or weights.dtype!=np.float32):
        raise ValueError('Exact original integer endpoints and FP32 source weights required')
    if min(sources.min(),targets.min())<0 or max(sources.max(),targets.max())>=n:
        raise ValueError('Original relation outside exact support')
    if not np.isfinite(weights).all() or np.any(weights<=0):
        raise ValueError('Nonpositive or nonfinite original relation; do not silently discard')
    order=np.lexsort((targets,sources))
    a=sources[order].astype(np.int64);b=targets[order].astype(np.int64);w=weights[order]
    if np.any((a[1:]==a[:-1])&(b[1:]==b[:-1])):raise ValueError('Duplicate original directed relation')
    same=a==b;keep=~same
    if not keep.any():raise ValueError('No nonself positive relation')
    report=dict(original_edges=len(a),original_mass=float(w.sum(dtype=np.float64)),
        removed_self_edges=int(same.sum()),removed_self_mass=float(w[same].sum(dtype=np.float64)),
        retained_nonself_same_family_edges=int(np.count_nonzero((families[a]==families[b])&keep)),
        retained_nonself_same_family_mass=float(w[(families[a]==families[b])&keep].sum(dtype=np.float64)))
    a=a[keep];b=b[keep];w=w[keep]
    degree=np.bincount(a,minlength=n).astype(np.int64)
    offsets=np.empty(n+1,np.int64);offsets[0]=0;np.cumsum(degree,out=offsets[1:])
    positive=np.flatnonzero(degree).astype(np.int64)
    arrays=dict(offsets=offsets,targets=b,original_weights=w,ordered_ids=ordered_ids.copy(),families=families.copy(),
        zero_degree_ids=ordered_ids[degree==0].copy())
    report.update(retained_edges=len(b),retained_mass=float(w.sum(dtype=np.float64)),
        positive_degree_anchors=len(positive),zero_degree_anchors=int(np.count_nonzero(degree==0)),
        maximum_degree=int(degree.max()),minimum_positive_degree=int(degree[positive].min()),
        positive_degree_families=len(np.unique(families[positive])))
    return arrays,report


def authenticate(source,identity):
    keys={'dataset','role_name','roles','source_manifest','family_closure','components','graph','edge_manifest','edge_archive'}
    if set(identity)!=keys or identity['dataset']!='monet' or identity['role_name']!='train_A_1000000':
        raise ValueError('Exact selected MONET A1M P4 support required')
    roles=read(checked(identity['roles']));graph=read(checked(identity['graph']))
    closure=read(checked(identity['family_closure']));manifest=read(checked(identity['edge_manifest']))
    if source.ds!='monet' or bind(source.role_path)!=identity['roles'] or source.roles!=roles:
        raise ValueError('Guarded source/role identity differs')
    checked(identity['source_manifest'])
    if roles['source_manifest']!=identity['source_manifest'] or closure['source_manifest']!=identity['source_manifest']:
        raise ValueError('Source manifest lineage differs')
    if roles['dataset']!='monet' or roles['status']!='complete' or roles['confirmation_status']!='sealed_metadata_only':
        raise ValueError('Invalid/protected source role status')
    if roles['closure']!=identity['family_closure'] or closure['status']!='complete' or closure['dataset']!='monet' or closure['protected_outcomes_opened']:
        raise ValueError('Unapproved family closure')
    if closure['components']!=identity['components']:raise ValueError('Family component binding differs')
    if graph['status']!='complete' or not graph['gate_passed'] or graph['dataset']!='monet' or graph['actual_n']!=1000000:
        raise ValueError('Complete qualified real A1M graph required')
    training=roles['records'][identity['role_name']]
    if training['rows']!=1000000 or not training['complete_families'] or training!=graph['training_role']:
        raise ValueError('Graph population differs from source role')
    if graph['roles']!=identity['roles'] or graph['source_bindings']!=source.source_bindings:
        raise ValueError('Canonical source and graph lineage differ')
    if (manifest['graph_receipt']!=identity['graph'] or manifest['role_binding']!=training or
        manifest['n_nodes']!=1000000 or manifest['data_len']!=1000000 or
        manifest['normalized_input_full_sha256']!=graph['normalized_input_sha256']):
        raise ValueError('Original fuzzy edge receipt differs from graph/canonical input')
    role=source.role(identity['role_name'])
    components=np.load(checked(identity['components']),mmap_mode='r',allow_pickle=False)
    if components.ndim!=1 or components.dtype!=np.uint32 or len(components)!=closure['full_source_rows']:
        raise ValueError('Invalid full family-component map')
    rows=np.asarray(role.rows)
    if len(role)!=1000000 or rows.ndim!=1 or rows.dtype.kind not in 'iu' or np.any(rows<0) or np.any(rows>=len(components)):
        raise ValueError('Training selector outside the canonical family map')
    actual_ids=np.asarray(role.ids)
    declared_rows=np.load(checked(training['selector']),mmap_mode='r',allow_pickle=False)
    declared_ids=np.load(checked(training['ids']),mmap_mode='r',allow_pickle=False)
    if (actual_ids.ndim!=1 or actual_ids.dtype.kind not in 'iu' or
        declared_rows.ndim!=1 or declared_rows.dtype.kind not in 'iu' or
        declared_ids.ndim!=1 or declared_ids.dtype.kind not in 'iu' or
        not np.array_equal(rows,declared_rows) or not np.array_equal(actual_ids,declared_ids) or
        not np.array_equal(actual_ids,rows)):
        raise ValueError('Exact MONET canonical ID/selector equivalence or guarded role values changed')
    families=np.asarray(components[rows],np.uint32).copy();ids=actual_ids.astype(np.int64)
    if len(np.unique(ids))!=1000000 or len(np.unique(families))!=training['families']:
        raise ValueError('Support identity/family count differs')
    del components
    return role,ids,families,manifest


def prepare(source,identity,output):
    output=Path(output)
    if output!=output.resolve() or output==ROOT/'phase-b' or not output.is_relative_to(ROOT/'phase-b') or output.exists():
        raise ValueError('New canonical owned P4 graph scope required')
    started=time.monotonic();role,ids,families,manifest=authenticate(source,identity)
    output.mkdir(parents=True);timings=dict(authentication_seconds=time.monotonic()-started)
    before=time.monotonic();raw=output/'restored-original-fuzzy-edges.npz'
    restored=restore_graph(checked(identity['edge_archive']),raw,expected_archive_sha256=identity['edge_archive']['sha256'],
        expected_raw_sha256=manifest['graph_sha256'],expected_raw_bytes=manifest['graph_bytes'])
    timings['restore_seconds']=time.monotonic()-before;before=time.monotonic()
    with np.load(raw,allow_pickle=False) as original:
        if set(original.files)!={'sources','targets','weights','n_nodes'} or int(original['n_nodes'])!=1000000:
            raise ValueError('Original directed source graph schema differs')
        if len(original['sources'])!=manifest['n_edges']:raise ValueError('Original edge count differs')
        arrays,report=canonical_graph(original['sources'],original['targets'],original['weights'],ids,families)
    timings['load_canonicalize_seconds']=time.monotonic()-before
    if report['positive_degree_anchors']<999000:
        immutable(output/'coverage-failure.json',dict(status='failed_qualification',policy=POLICY,identity=identity,
            source_graph=report,zero_degree_ids=save_array(output/'zero_degree_ids.npy',arrays['zero_degree_ids']),
            reason='Fewer than999000 positive-degree anchors; no negative-only exposure substitution.',created_utc=now()))
        raise ValueError('Original eligible graph cannot meet fixed P4 positive-anchor gate')
    before=time.monotonic();bindings={name:save_array(output/(name+'.npy'),value) for name,value in arrays.items()}
    timings['serialize_hash_seconds']=time.monotonic()-before
    record=dict(schema='p4-training-graph-assets-v1',status='complete',identity=identity,policy=POLICY,rows=1000000,
        canonical_input_sha256=manifest['normalized_input_full_sha256'],source_graph=report,arrays=bindings,
        raw_recovery=restored,timings=timings,elapsed_before_receipt_seconds=time.monotonic()-started,created_utc=now(),
        logical_array_bytes=sum(value.nbytes for value in arrays.values()),
        source_law='Uniform positive-degree anchor cycle and unique outgoing-neighbor draw; no edge-weight sampling, family filtering or negative complement construction.',
        limitations='Graph assets only. Supervised producer completion, raw retirement, native event parity and full fit exposure/quality/cost remain separate obligations.')
    immutable(output/'complete.json',record)
    intent=dict(status='retirement_intended',artifact=restored,producer=bind(output/'complete.json'),
        inherited_archive=identity['edge_archive'],reason='Only this owned reconstruction; exact inherited archive remains.',created_utc=now())
    immutable(output/'raw-retirement-intent.json',intent)
    checked(dict(path=str(raw),sha256=manifest['graph_sha256']));raw.unlink();sync_directory(output)
    immutable(output/'raw-retirement-complete.json',dict(status='retired',intent=bind(output/'raw-retirement-intent.json'),completed_utc=now()))
    return record


def load(binding):
    record=read(checked(binding))
    if record['schema']!='p4-training-graph-assets-v1' or record['status']!='complete' or record['policy']!=POLICY or record['rows']!=1000000:
        raise ValueError('Exact complete P4 graph producer required')
    arrays={}
    expected={'offsets','targets','original_weights','ordered_ids','families','zero_degree_ids'}
    if set(record['arrays'])!=expected:raise ValueError('Exact graph asset roster required')
    for name,artifact in record['arrays'].items():
        value=np.load(checked(artifact),mmap_mode='r',allow_pickle=False)
        if list(value.shape)!=artifact['shape'] or str(value.dtype)!=artifact['dtype'] or value.nbytes!=artifact['logical_bytes']:
            raise ValueError('Graph array metadata differs: '+name)
        arrays[name]=value
    return record,arrays
