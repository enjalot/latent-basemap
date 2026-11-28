"""M2 source preparation: immutable roles and original undirected supervision.

This task does not fit books, project parents, or inspect candidate quality.
All new arrays use sorted stable IDs for the training role, with an explicit
permutation back to its inherited canonical input cache.
"""
from pathlib import Path
import sys
import time
import traceback

from .durable_common import bind, checked, read, write


def prepare(spec, out, np):
    from .owner_r4_assets_v1 import save_array
    from .sources import Source
    from .p1_pipeline_v1 import clamp_known_import_effects
    science = read(checked(spec['scientific']))
    cache = read(checked(science['source_cache']))['result']
    graph = read(checked(science['graph_cache']))['result']
    original = read(checked(science['roles']['roles_manifest']))
    components = np.load(checked(science['source_components']), mmap_mode='r', allow_pickle=False)
    train = cache['roles']['train_A_1000000']
    ids = np.load(checked(train['ids']), allow_pickle=False).astype(np.uint64)
    families = np.load(checked(train['families']), allow_pickle=False)
    order = np.argsort(ids, kind='stable')
    if len(ids) != 1000000 or len(np.unique(ids)) != len(ids):
        raise ValueError('Exact unique-ID A1M role required')
    graph_ids = np.load(checked(graph['arrays']['ids']), allow_pickle=False)
    if not np.array_equal(ids[order], graph_ids):
        raise ValueError('Original graph stable-ID order differs')
    if cache['canonical']['train_A_1000000']['canonical_bytes_sha256'] != science['graph']['canonical_A1M_sha256_declared']:
        raise ValueError('Canonical training source changed')
    roles = {'train': dict(ids=save_array(out/'retained/train-ids.npy', ids[order]),
              families=save_array(out/'retained/train-families.npy', families[order]),
              positions=save_array(out/'retained/train-positions.npy', order.astype(np.int64)),
              canonical_parent=cache['canonical']['train_A_1000000'], rows=1000000,
              source_role=original['records']['train_A_1000000'])}
    reference = cache['roles']['reference_clean']
    roles['reference'] = dict(ids=reference['ids'], families=reference['families'],
        canonical_parent=cache['canonical']['reference_clean'], rows=1000000,
        source_role=original['records']['reference_clean'])
    source = Source('openalex')
    guard, _ = clamp_known_import_effects()
    try:
        if bind(source.role_path) != {k: science['roles']['roles_manifest'][k] for k in ('path', 'sha256')}:
            raise ValueError('Source role manifest changed')
        for name, role_name, count in [('query', 'dev', 4096), ('calibration', 'calibration', 1024)]:
            role = source.role(role_name, count)
            values = np.empty((count, 768), np.float32)
            for first in range(0, count, 1024):
                values[first:first+1024] = role[first:first+1024]
            roles[name] = dict(ids=save_array(out/'retained'/f'{name}-ids.npy', np.asarray(role.ids, np.uint64)),
                families=save_array(out/'retained'/f'{name}-families.npy', np.asarray(components[role.rows], np.int64)),
                canonical_parent=save_array(out/'retained'/f'{name}-canonical.npy', values), rows=count,
                source_role=original['records'][role_name])
    finally:
        source.close()
        components._mmap.close()
    family_sets = {k: set(np.load(checked(v['families']), allow_pickle=False).tolist()) for k,v in roles.items()}
    for first in family_sets:
        for second in family_sets:
            if first < second and family_sets[first].intersection(family_sets[second]):
                raise ValueError('M2 role families overlap: '+first+'/'+second)
    a = np.load(checked(graph['arrays']['a']), allow_pickle=False)
    b = np.load(checked(graph['arrays']['b']), allow_pickle=False)
    w = np.load(checked(graph['arrays']['weights']), allow_pickle=False)
    if len(a) != 24197696 or not (a.shape == b.shape == w.shape):
        raise ValueError('Original directed edge roster changed')
    if not np.isfinite(w).all() or np.any(w <= 0) or np.any(w > 1) or np.any(a == b) or np.any(a >= 1000000) or np.any(b >= 1000000):
        raise ValueError('Original graph edge validity failed')
    forward = np.flatnonzero(a < b)
    reverse = np.flatnonzero(a > b)
    forward = forward[np.lexsort((b[forward], a[forward]))]
    reverse = reverse[np.lexsort((a[reverse], b[reverse]))]
    if len(forward) != len(reverse) or not np.array_equal(a[forward], b[reverse]) or not np.array_equal(b[forward], a[reverse]):
        raise ValueError('Original graph lacks one-to-one symmetric counterparts')
    aa, bb, ww = a[forward], b[forward], w[forward]
    if np.any((aa[1:] == aa[:-1]) & (bb[1:] == bb[:-1])):
        raise ValueError('Duplicate original undirected edge identities')
    max_difference = float(np.max(np.abs(ww.astype(np.float64)-w[reverse].astype(np.float64))))
    if max_difference > 1e-7:
        raise ValueError('Unexplained original symmetric weight mismatch')
    graph_arrays = {k:save_array(out/'retained'/f'graph-{k}.npy', v) for k,v in [('a',aa),('b',bb),('weight',ww)]}
    sorted_families = families[order]
    return dict(roles=roles, graph=graph_arrays, directed_entries=len(a), unique_undirected_edges=len(aa),
        symmetric_max_weight_difference=max_difference,
        same_family_positive_edges=int((sorted_families[aa] == sorted_families[bb]).sum()),
        graph_reuse=science['graph_cache'], source_cache=science['source_cache'], scientific=spec['scientific'],
        family_disjoint=True, parent_projection='Not performed; original canonical singleton path still required.',
        scope='No new relationships, graph rebuild, books, fitted heads, or quality outcomes. Original i<j weight retained exactly; no family or neighbor filtering.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path); out=Path(spec['output']); (out/'retained').mkdir(parents=True,exist_ok=True); (out/'scratch').mkdir(exist_ok=True)
    started=time.monotonic()
    try:
        np,torch,guard=environment(spec)
        result=prepare(spec,out,np)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
