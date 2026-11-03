"""Full R3 source/code/view collision classes, with exact hash verification."""
from pathlib import Path
import gc
import hashlib
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_p1r3_fit_v1 import resolve_producers
from .owner_r4_assets_v1 import save_array
from . import p1r3_probes_v1 as probes


def array(binding, mmap=None):
    return np.load(checked(binding), mmap_mode=mmap, allow_pickle=False)


def digest(vector):
    return hashlib.sha256(memoryview(vector).cast('B')).digest()


def classify(values, ids, hash_vector=digest):
    """Hashes locate candidates; exact numeric equality defines every class."""
    n = len(ids)
    if (values.ndim != 2 or values.shape[0] != n or not n or
            values.dtype.kind not in 'fiu' or len(np.unique(ids)) != n):
        raise ValueError('Complete numeric vectors with unique stable IDs required')
    hashes = np.empty(n, dtype='V32')
    for first in range(0, n, 4096):
        block = np.array(values[first:first + 4096], copy=True, order='C')
        if not np.isfinite(block).all():
            raise ValueError('Nonfinite vector in exact collision population')
        block[block == 0] = 0
        for offset, row in enumerate(block):
            hashes[first + offset] = hash_vector(row)
    order = np.lexsort((ids, hashes))
    ordered_hash = hashes[order]
    starts = np.r_[0, np.flatnonzero(ordered_hash[1:] != ordered_hash[:-1]) + 1, n]
    sizes = np.diff(starts)
    classes = np.empty(n, np.uint32)
    classes[order] = np.repeat(np.arange(len(sizes), dtype=np.uint32), sizes)
    next_class = len(sizes)
    verified = hash_collisions = 0
    for group in np.flatnonzero(sizes > 1):
        positions = order[starts[group]:starts[group + 1]]
        representative = np.array(values[positions[0]], copy=True)
        identical = True
        for first in range(0, len(positions), 4096):
            selected = positions[first:first + 4096]
            block = np.asarray(values[selected])
            if not np.all(block == representative):
                identical = False
                break
        if identical:
            verified += len(positions) - 1
            continue
        # Only an actual hash collision reaches this branch in real scans.
        representatives = [(representative, int(group))]
        for position in positions[1:]:
            vector = np.asarray(values[position])
            for previous, label in representatives:
                if np.array_equal(vector, previous):
                    classes[position] = label
                    verified += 1
                    break
                hash_collisions += 1
            else:
                classes[position] = next_class
                representatives.append((np.array(vector, copy=True), next_class))
                next_class += 1
    counts = np.bincount(classes, minlength=next_class)
    if np.any(counts == 0) or int(counts.sum()) != n:
        raise AssertionError('Exact collision classes do not partition the population')
    return classes, dict(rows=n, dimension=values.shape[1], dtype=str(values.dtype),
        classes=next_class, verified_equal_hash_numeric_comparisons=verified,
        unequal_vectors_with_equal_hash_comparisons=hash_collisions,
        equality='Exact finite numeric equality in the actual saved dtype, signed zeros equal. SHA256 only accelerates candidates; all non-singleton hash buckets verified numerically.')


def statistics(classes, source_classes, membership=None):
    if membership is not None:
        keys = np.empty(len(classes), dtype=[('coordinate_class', '<u4'), ('view', '<i8')])
        keys['coordinate_class'], keys['view'] = classes, membership
        _, classes = np.unique(keys, return_inverse=True)
        classes = classes.astype(np.uint32)
    counts = np.bincount(classes)
    duplicates = np.flatnonzero(counts > 1)
    selected = counts[classes] > 1
    distinct = np.ones(len(counts), np.int64)
    if np.any(selected):
        pairs = np.empty(int(selected.sum()), dtype=[('output', '<u4'), ('source', '<u4')])
        pairs['output'], pairs['source'] = classes[selected], source_classes[selected]
        unique = np.unique(pairs)
        distinct[duplicates] = np.bincount(unique['output'], minlength=len(counts))[duplicates]
    collision = duplicates[distinct[duplicates] > 1]
    return dict(total_rows=len(classes), unique_output_addresses=len(counts), duplicate_address_groups=len(duplicates),
        rows_in_duplicate_address_groups=int(counts[duplicates].sum()), largest_address_group=int(counts.max()),
        distinct_source_collision_groups=len(collision), rows_in_distinct_source_collision_groups=int(counts[collision].sum()),
        distinct_source_classes_in_collision_groups=int(distinct[collision].sum()),
        distinct_source_collision_pairs=sum(int(v) * (int(v) - 1) // 2 for v in distinct[collision]),
        groups_with_only_identical_source_inputs=int(np.sum(distinct[duplicates] == 1)),
        duplicate_group_ids=duplicates, duplicate_group_sizes=counts[duplicates],
        duplicate_group_distinct_sources=distinct[duplicates]), classes


def qualification():
    source = np.array([[1., 0.], [1., -0.], [2., 0.], [3., 0.], [4., 0.]], np.float32)
    output = np.array([[0., 0.], [-0., 0.], [0., 0.], [1., 1.], [2., 2.]], np.float64)
    ids = np.array([9, 3, 7, 2, 6], np.int64)
    s, _ = classify(source, ids, lambda row: b'x' * 32)
    o, audit = classify(output, ids, lambda row: b'x' * 32)
    result, _ = statistics(o, s)
    assert result['unique_output_addresses'] == 3 and result['distinct_source_collision_groups'] == 1
    assert result['duplicate_group_sizes'].tolist() == [3] and result['duplicate_group_distinct_sources'].tolist() == [2]
    address, _ = statistics(o, s, np.array([0, 0, 1, 0, 0]))
    assert address['distinct_source_collision_groups'] == 0
    tiny = np.array([[1.], [np.nextafter(1., 2.)]], np.float64)
    labels, _ = classify(tiny, np.arange(2), lambda row: b'x' * 32)
    assert labels[0] != labels[1]
    assert audit['unequal_vectors_with_equal_hash_comparisons'] > 0
    return dict(forced_hash_collision_verified=True, signed_zero_equal=True,
                exact_FP64_distinctions_preserved=True, raw_vs_named_view_distinguished=True)


def run(spec, out):
    fixture = qualification()
    base = read(checked(spec['base_result']))['result']
    source_record = None if spec['group'] == 'base' else read(checked(spec['source_classes_result']))['result']
    route = read(checked(spec['route_result']))['result'] if spec.get('route_result') else None
    head = read(checked(spec['head_result']))['result'] if spec.get('head_result') else None
    if head is not None and 'endpoints' not in head:
        return dict(status='undefined_original_head_prerequisite', fixture=fixture, reason=head, scientific_rejection=False)
    records, sources = {}, {}
    for role in ('train_A_1000000', 'reference_clean', 'dev', 'fitted_A'):
        ids = array(base['roles'][role]['ids'])
        directory = out / 'retained' / role
        directory.mkdir()
        if spec['group'] == 'base':
            source = array(base['roles'][role]['canonical'], 'r')
            source_classes, audit = classify(source, ids)
            sources[role] = dict(classes=save_array(directory / 'canonical-source-classes.npy', source_classes),
                audit=audit, canonical=base['roles'][role]['canonical'], ids=base['roles'][role]['ids'],
                scope='Independent complete population; no cross-population injectivity claim.')
            source._mmap.close()
        else:
            item = source_record['source_classes'][role]
            if item['canonical'] != base['roles'][role]['canonical'] or item['ids'] != base['roles'][role]['ids']:
                raise ValueError('Complete original source-class population differs')
            source_classes = array(item['classes'])
            sources[role] = item

        def observe(name, values, value_source, member=None, preclassified=None):
            if preclassified is None:
                labels, audit = classify(values, ids)
            else:
                labels, audit = preclassified
            path = directory / name
            path.mkdir()
            views = {}
            for kind, memberships in [('raw', None)] + ([] if member is None else [('named_view', member)]):
                summary, addresses = statistics(labels, source_classes, memberships)
                arrays = {key: value for key, value in summary.items() if isinstance(value, np.ndarray)}
                for key, value in arrays.items():
                    summary[key] = save_array(path / (kind + '-' + key + '.npy'), value)
                summary['all_row_equivalence_classes'] = save_array(path / (kind + '-classes.npy'), addresses)
                views[kind] = summary
            records[role + '/' + name] = dict(audit=audit, views=views, coordinate_source=value_source,
                source_classes=sources[role]['classes'], rows=len(ids),
                pair_scope='Unordered pairs of distinct canonical-source classes per output class; not multiplicity-weighted record pairs.')
            write(out / 'progress.json', dict(completed=list(records), group=spec['group']))

        if spec['group'] == 'base':
            observe('canonical768', None, base['roles'][role]['canonical'], preclassified=(source_classes, sources[role]['audit']))
            for key in ('t', 'root'):
                values = array(base['roles'][role][key], 'r')
                observe('t64' if key == 't' else 'root3D', values, base['roles'][role][key])
                values._mmap.close()
            t = array(base['roles'][role]['t'], 'r')
            temporary = out / 'scratch' / (role + '-u64.npy')
            u = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float64, shape=t.shape)
            zeros = 0
            for first in range(0, len(t), 8192):
                values, z = probes.source_u(t[first:first + 8192])
                u[first:first + len(values)] = values
                zeros += z
            u.flush()
            ubinding = dict(**bind(temporary), shape=list(u.shape), dtype=str(u.dtype), zero_norm_rows=zeros)
            observe('u64', u, ubinding)
            u._mmap.close()
            t._mmap.close()
            size = temporary.stat().st_size
            temporary.unlink()
            records[role + '/u64']['retired_owned_scratch'] = dict(binding=ubinding, bytes=size,
                reason='Exact class evidence retained; u64 is fully reconstructible from bound t64 and original ordered normalization.')
        elif spec['group'] == 'routes':
            if route['updates'] != spec['endpoint']:
                raise ValueError('Wrong original routing endpoint')
            for arm in ('beta0', 'beta025'):
                for key in ('code', 'path'):
                    binding = route['arms'][arm]['roles'][role][key]
                    values = array(binding, 'r')
                    observe(arm + '-' + ('z32' if key == 'code' else 'path'), values, binding)
                    values._mmap.close()
        elif spec['group'] == 'heads':
            membership = array(route['arms'][spec['arm']]['roles'][role]['path'], 'r')
            for endpoint in ('40960', '81920'):
                for graph in ('raw', 'compiled'):
                    binding = head['endpoints'][endpoint]['roles'][role][graph]
                    values = array(binding, 'r')
                    for depth in range(1, 5):
                        observe('u' + endpoint + '-' + graph + '-depth' + str(depth),
                            values[:, depth - 1], dict(array=binding, prefix_depth=depth), membership[:, depth - 1])
                    values._mmap.close()
            membership._mmap.close()
        else:
            raise ValueError('Unknown original collision group')
        del source_classes, ids
        gc.collect()
    return dict(group=spec['group'], fixture=fixture, source_classes=sources, collisions=records,
        scientific=spec['scientific'], base=spec['base_result'], route=spec.get('route_result'), head=spec.get('head_result'),
        head_input_equivalence=dict(source=spec.get('source_classes_result'), stage='t64',
            proof='For each fixed saved head, input is concatenation[SiLU(W0t+b0);t]. Equality of t implies equality of the whole deterministic input, and equality of the whole input implies equality of its verbatim t tail. Thus its exact collision partition equals t64, independently of head parameters; no large duplicated feature cache is needed.'),
        limitation='Exact finite numeric equivalence on each named full population. No near-collision, neighborhood-fidelity or cross-population injectivity claim. Named view IDs distinguish local coordinate frames. Preprocessing loss, path co-membership and model-output collapse remain different stages.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    guard = threadpool_limits(1)
    try:
        resolve_producers(spec)
        result = run(spec, out)
        write(out / 'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
              scientific_rejection=False, elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
