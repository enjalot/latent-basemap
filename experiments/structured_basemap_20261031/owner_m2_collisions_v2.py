"""Full M2 canonical/source, frozen-feature and named-view collision inventory."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .architecture_collisions_v1 import _view, canonical, digest, POLICY
from .owner_m4_truth_v1 import Rows
from .owner_r4_truth_v1 import bundle


def array(binding):
    return np.load(checked(binding), allow_pickle=False)


def run(spec, out):
    source = read(spec['source_result'])['result']
    books = read(spec['books_result'])['result']
    parents = read(checked(books['parents']))['result']
    projection = read(spec['projection_result'])['result']
    active = array(books['registries']['RQ']['active'])
    results = {}
    for role in ('query', 'reference'):
        population = source['roles'][role]
        ids = array(population['ids'])
        paths = array(books['routes']['RQ'][role]['paths'])
        reader = Rows(population)
        if len(ids) != len(reader) or len(np.unique(ids)) != len(ids):
            raise ValueError('Complete ordered source role required')
        try:
            fingerprints = np.empty((len(ids), 1), dtype='V32')
            for first in range(0, len(ids), 4096):
                last = min(first+4096, len(ids))
                block = canonical(reader[np.arange(first, last)], last-first, 768)
                for offset, vector in enumerate(block):
                    fingerprints[first+offset, 0] = np.void(digest(vector))
            grouped = _view(fingerprints, reader, ids, None, digest)
            classes = grouped['unique_output_addresses'] + sum(int(k)-1 for k in grouped['duplicate_group_distinct_sources'])
            name = role+'-canonical768-equivalence'
            destination = out/'retained'/(name+'.json')
            write(destination, bundle(destination.with_suffix('.npz'), dict(source_equivalence_classes=classes,
                duplicate_records_beyond_one_per_class=len(ids)-classes,
                **grouped, scope='All768 canonical FP32 coordinates, numeric signed-zero equality. SHA256 groups accelerate exact input equivalence only; matching hashes are verified against original vectors, and distinct source classes within any hash bucket counted separately. Hash collisions are not map collisions.')))
            results[name] = bind(destination)
            del fingerprints, grouped

            def publish(name, coordinates, rows=None, memberships=None):
                coordinate = np.asarray(coordinates)
                take = np.arange(len(ids)) if rows is None else rows
                if coordinate.shape[0] != len(take) or coordinate.ndim != 2 or coordinate.dtype != np.float32 or not np.isfinite(coordinate).all():
                    raise ValueError('Finite complete selected coordinate population required')
                selected_reader = reader if rows is None else Rows(population, rows)
                try:
                    record = dict(raw_coordinates=_view(coordinate, selected_reader, ids[take], None, digest))
                    if memberships is not None:
                        record['named_view_addresses'] = _view(coordinate, selected_reader, ids[take], memberships, digest)
                    destination = out/'retained'/(name+'.json')
                    bindings = {}
                    for view, values in record.items():
                        target = out/'retained'/(name+'-'+view+'.json')
                        write(target, bundle(target.with_suffix('.npz'), values))
                        bindings[view] = bind(target)
                    write(destination, dict(views=bindings, total_role_rows=len(ids),
                        tested_rows=len(take), excluded_inactive_rows=len(ids)-len(take),
                        policy=POLICY, source_population=population))
                    results[name] = bind(destination)
                    write(out/'progress.json', dict(completed=list(results)))
                finally:
                    if rows is not None:
                        selected_reader.close()

            raw_h = array(parents['features'][role]['g16'])
            root = array(books['normalized'][role]['root'])
            standardized_h = array(books['normalized'][role]['h'])
            publish(role+'-raw-neural16', raw_h)
            publish(role+'-standardized16', standardized_h)
            publish(role+'-root2', root)
            publish(role+'-standardized16-root2-composite18', np.c_[standardized_h, root])
            del raw_h, standardized_h, root
            for key, bindings in projection['coordinates'].items():
                coordinates = array(bindings[role])
                for depth in (1, 2, 3):
                    rows = np.flatnonzero(active[paths[:, depth-1]])
                    publish(role+'-'+key+'-depth'+str(depth), coordinates[rows, depth-1], rows, paths[rows, depth-1])
                del coordinates
        finally:
            reader.close()
    return dict(inventories=results, scientific=spec['scientific'], books=bind(spec['books_result']),
        projection=bind(spec['projection_result']), scope='Exact source-distinct collisions on complete dev4096 and clean reference1M populations. All six saved C/A/U heads at each actual named depth: raw coordinates and (prefix, coordinate) addresses. Inactive nodes are not served views and are explicitly excluded; raw-depth root placeholders are not counted as learned-head outputs. Raw16, standardized16, root2 and actual[standardized16,root2] input inventory separate source equivalence from learned collapse. No tolerance collisions, jitter, new fit or global injectivity theorem.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    guard = threadpool_limits(1)
    started = time.monotonic()
    try:
        result = run(spec, out)
        write(out/'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), scientific_rejection=False, elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
