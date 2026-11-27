"""Bounded CPU arithmetic/cost fixtures for the original R3 application scans."""
from pathlib import Path
import sys
import time
import traceback
from .durable_common import read, write


def run():
    import numpy as np
    from threadpoolctl import threadpool_limits
    from .owner_p1r3_navigation_v1 import qualification as navigation_qualification
    from .owner_p1r3_collisions_v1 import qualification, classify, statistics
    guard = threadpool_limits(1)
    navigation = navigation_qualification()
    collisions = qualification()
    n = 65536
    ids = np.arange(n, dtype=np.int64)
    costs = {}
    for label, dimension, dtype in [('canonical768', 768, np.float32), ('u64', 64, np.float64), ('code32', 32, np.float32)]:
        values = np.zeros((n, dimension), dtype=dtype)
        values[:, 0] = ids
        start = time.perf_counter()
        classes, audit = classify(values, ids)
        summary, _ = statistics(classes, ids.astype(np.uint32))
        costs[label] = time.perf_counter() - start
        assert audit['classes'] == n and summary['distinct_source_collision_groups'] == 0
        del values, classes
    leaf = ids % 16
    paths = np.column_stack((1 + leaf // 8, 3 + leaf // 4, 7 + leaf // 2, 15 + leaf)).astype(np.int64)
    start = time.perf_counter()
    classes, audit = classify(paths, ids)
    summary, _ = statistics(classes, ids.astype(np.uint32))
    costs['path'] = time.perf_counter() - start
    assert audit['classes'] == 16 and summary['largest_address_group'] == 4096
    assert summary['distinct_source_collision_groups'] == 16
    assert summary['distinct_source_collision_pairs'] == 16 * 4096 * 4095 // 2
    coordinates = np.zeros((n, 3), np.float32)
    coordinates[:, 0] = ids % 300
    start = time.perf_counter()
    classes, audit = classify(coordinates, ids)
    raw, _ = statistics(classes, ids.astype(np.uint32))
    named, _ = statistics(classes, ids.astype(np.uint32), paths[:, 3])
    costs['head3_raw_and_named'] = time.perf_counter() - start
    assert named['distinct_source_collision_pairs'] < raw['distinct_source_collision_pairs']
    return dict(navigation=navigation, collisions=collisions, rows=n, exact_class_count_oracles=True,
        seconds=costs, scope='Synthetic arithmetic and65536-row allwidth/dense-collision cost fixtures only. No corpus or candidate outcomes. Full original populations remain queued consumers.',
        full1M_extrapolation_multiplier_with_sort_and_work_headroom=(1000000 / n) * (20 / 16) * 1.25)


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    start = time.monotonic()
    try:
        result = run()
        write(out / 'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic() - start))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic() - start))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
