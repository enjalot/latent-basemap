"""Original M3 evaluation populations, independent of candidate outcomes."""
from pathlib import Path
import resource
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def prepare(spec, out, np):
    from .sources import Source
    from .p1_pipeline_v1 import clamp_known_import_effects
    from .owner_r4_assets_v1 import save_array
    science = read(checked(spec['scientific']))
    original = read(checked(spec['source_result']))['result']['datasets'][spec['dataset']]
    producer = read(checked(original['producer']))['result']
    cache_binding = producer['source_cache_result']
    cache = read(checked(cache_binding))['result']
    registration = science['source_and_roles'][spec['dataset']]
    source = Source(spec['dataset'])
    guard, _ = clamp_known_import_effects()
    try:
        if bind(source.role_path)['sha256'] != registration['role_manifest']['sha256']:
            raise ValueError('Original source roles differ')
        roles = {}
        for name, count in [('calibration', 8192), ('dev', 4096), ('fitted_A', 512)]:
            reader = source.role(name, count)
            x = np.array(reader[np.arange(count)], dtype=np.float32, copy=True)
            ids = np.asarray(reader.ids, np.int64).copy()
            role = registration['roles'][name]
            families = np.load(checked(role['query_families']), allow_pickle=False)[:count].astype(np.int64)
            expected = np.load(checked(role['ids']), mmap_mode='r', allow_pickle=False)
            if not np.array_equal(ids, expected[:count]) or len(np.unique(families)) != count:
                raise ValueError('Original query order or distinct-family population differs')
            expected._mmap.close()
            if name in cache['roles']:
                old = cache['roles'][name]
                old_ids = np.load(checked(old['ids']), allow_pickle=False)
                old_families = np.load(checked(old['families']), allow_pickle=False)
                old_x = np.load(checked(cache['canonical'][name]), mmap_mode='r', allow_pickle=False)
                n = len(old_ids)
                if (not np.array_equal(ids[:n], old_ids) or
                        not np.array_equal(families[:n], old_families) or
                        not np.array_equal(x[:n].view(np.uint32), old_x.view(np.uint32))):
                    raise ValueError('Inherited source-cache prefix differs')
                old_x._mmap.close()
            roles[name] = dict(rows=count, original_role=role,
                canonical=save_array(out/'retained'/(name+'-canonical.npy'), x),
                ids=save_array(out/'retained'/(name+'-ids.npy'), ids),
                families=save_array(out/'retained'/(name+'-families.npy'), families))
            write(out/'progress.json', dict(completed_query_roles=list(roles)))
        for name in ('reference_clean', 'train_A_1000000'):
            cached = cache['roles'][name]
            ids = np.load(checked(cached['ids']), allow_pickle=False)
            families = np.load(checked(cached['families']), allow_pickle=False)
            expected = np.load(checked(registration['roles'][name]['ids']), mmap_mode='r', allow_pickle=False)
            if len(ids) != 1000000 or len(families) != 1000000 or not np.array_equal(ids, expected[:1000000]):
                raise ValueError('Original full-million reference order differs')
            expected._mmap.close()
            roles[name] = dict(rows=1000000, canonical=cache['canonical'][name],
                ids=cached['ids'], families=cached['families'],
                original_role=registration['roles'][name], inherited_cache=cache_binding)
        return dict(dataset=spec['dataset'], roles=roles, source=spec['source_result'],
            scientific=spec['scientific'], reference_cache=cache_binding,
            panels=dict(primary=dict(query='dev', queries=4096, reference='reference_clean'),
                fitted=dict(query='fitted_A', queries=512, reference='train_A_1000000'),
                unseen=dict(query='dev', queries=512, reference='train_A_1000000')),
            canonical_input='Guarded FP32 before model-only FP16 roundtrip; original MONET PCA byte checks retained.',
            actual_source_read_seconds=source.read_seconds,
            actual_source_PCA_seconds=source.pca_seconds,
            host_process_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            inherited_cost='Exact source/reference cache reused from R4/P3, attributed to original receipts once. New materialization and verification charged here.',
            scope='All original calibration8192/dev4096/fitted512 and both full1M references. No candidate outcomes or protected roles.')
    finally:
        source.close()


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    start = time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np, torch, guard = environment(spec)
        result = prepare(spec, out, np)
        write(out/'result.json', dict(status='complete', result=result,
            elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc),
            traceback=traceback.format_exc(), scientific_rejection=False,
            elapsed_seconds=time.monotonic()-start))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
