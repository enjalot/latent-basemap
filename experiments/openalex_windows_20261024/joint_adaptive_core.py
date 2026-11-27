"""Coverage-gated particle splitting with inherited exact neighbor prefixes."""
import numpy as np
import time


def diagnostics(indices, labels, minimum=512, retention=.9, tail=.5):
    positive = indices[:, 1:16]
    kept = (labels[positive] == labels[:, None]).mean(axis=1)
    available = (labels[indices[:, 1:]] == labels[:, None]).sum(axis=1)
    records = []
    for side in range(2):
        rows = np.flatnonzero(labels == side)
        bottom = max(1, int(np.ceil(len(rows)*.1)))
        records.append(dict(population=len(rows), mean=float(kept[rows].mean()),
            bottom_decile_mean=float(np.sort(kept[rows])[:bottom].mean()),
            minimum_available=int(available[rows].min())))
    accept = all(r['population'] >= minimum and r['mean'] >= retention and
                 r['bottom_decile_mean'] >= tail and r['minimum_available'] >= 15 for r in records)
    return bool(accept), records


def filtered(indices, labels, side):
    """Filtering an exact prefix is exact when it contains at least k members."""
    selected = np.flatnonzero(labels == side)
    reverse = np.full(len(labels), -1, np.int32)
    reverse[selected] = np.arange(len(selected))
    candidates = indices[selected, 1:]
    keep = labels[candidates] == side
    assert (keep.sum(axis=1) >= 15).all()
    order = np.argsort(~keep, axis=1, kind='stable')[:, :15]
    positive = reverse[np.take_along_axis(candidates, order, axis=1)]
    result = np.column_stack((np.arange(len(selected)), positive)).astype(np.int32)
    assert (result >= 0).all() and not (result[:, 1:] == np.arange(len(selected))[:, None]).any()
    return selected, result


def task(args):
    graph_file, local_path, factor, seed, updates = args
    from threadpoolctl import threadpool_limits
    from .joint_bh_core import layout
    with threadpool_limits(limits=1):
        start = time.monotonic()
        g = np.load(graph_file)
        rows = g['rows']
        z = np.asarray(np.load(local_path, mmap_mode='r')[rows], np.float64)
        z -= z.mean(axis=0)
        z *= factor
        value = layout(z, g['indices'], seed, updates=updates)
        return rows, value, time.monotonic()-start
