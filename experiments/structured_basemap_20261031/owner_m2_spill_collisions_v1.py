"""Exact source/input/output collisions for every original M2 R3 endpoint.

Core and auxiliary occurrences are combined by named physical view. Missing
auxiliary placeholders are excluded; repeated source identities across views
remain distinguishable from collisions between different canonical inputs.
"""
from pathlib import Path
import gc
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_p1r3_fit_v1 import resolve_producers
from .architecture_collisions_v1 import _view, canonical, digest, POLICY
from .owner_m4_truth_v1 import Rows
from .owner_r4_truth_v1 import bundle


def array(binding):
    return np.load(checked(binding), allow_pickle=False)


class JointRows:
    def __init__(self, populations):
        self.readers = [Rows(p) for p in populations]
        self.offsets = np.r_[0, np.cumsum([len(r) for r in self.readers])]
        self.shape = (int(self.offsets[-1]), 768)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, indices):
        indices = np.asarray(indices, np.int64)
        values = np.empty((len(indices), 768), np.float32)
        for i, reader in enumerate(self.readers):
            take = (indices >= self.offsets[i]) & (indices < self.offsets[i + 1])
            if take.any():
                values[take] = reader[indices[take] - self.offsets[i]]
        return values

    def close(self):
        for reader in self.readers:
            reader.close()


class SubsetRows:
    def __init__(self, reader, rows):
        self.reader, self.rows = reader, rows
        self.shape = (len(rows), 768)

    def __getitem__(self, indices):
        return self.reader[self.rows[indices]]

    def close(self):
        pass


def run(spec, out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prepared = read(checked(spec['preparation_result']))['result']
    projection = read(checked(spec['projection_result']))['result']
    source = read(checked(prepared['source']))['result']
    if projection['pilot'] or projection['preparation'] != spec['preparation_result']:
        raise ValueError('Original full production projection required')
    expected = {f'{arm}-u{update}' for arm in ('B', 'T', 'O') for update in (16384, 65536)}
    if set(projection['coordinates']) != expected:
        raise ValueError('All six saved heads required')
    results = {}
    model_states = {name: torch.load(checked(projection['models'][name]), map_location='cpu', weights_only=False)
                    for name in sorted(expected)}

    def publish(name, coordinates, reader, ids, views=None, extra=None):
        if not len(ids):
            results[name] = dict(status='undefined_empty_eligible_population', rows=0)
            return
        coordinates = np.asarray(coordinates)
        if coordinates.dtype != np.float32 or coordinates.ndim != 2 or not np.isfinite(coordinates).all():
            raise ValueError('Complete finite saved FP32 coordinates required')
        entries = {'raw': _view(coordinates, reader, ids, None, digest)}
        if views is not None:
            entries['named_view'] = _view(coordinates, reader, ids, views, digest)
        bindings = {}
        for key, values in entries.items():
            path = out / 'retained' / f'{name}-{key}.json'
            write(path, bundle(path.with_suffix('.npz'), values))
            bindings[key] = bind(path)
        results[name] = dict(inventories=bindings, rows=len(ids),
            distinct_stable_ids=int(np.unique(ids).size), metadata=extra or {})
        write(out / 'progress.json', dict(completed=list(results)))

    for role in ('train', 'reference', 'query', 'query_reference'):
        roles = ('query', 'reference') if role == 'query_reference' else (role,)
        populations = [source['roles'][r] for r in roles]
        ids = np.concatenate([array(population['ids']) for population in populations])
        expected_count = {'train': 1000000, 'reference': 1000000, 'query': 4096, 'query_reference': 1004096}[role]
        if len(ids) != expected_count or len(np.unique(ids)) != len(ids):
            raise ValueError('Original full ordered population required')
        reader = JointRows(populations)
        try:
            fingerprints = np.empty((len(ids), 1), dtype='V32')
            for first in range(0, len(ids), 4096):
                last = min(first + 4096, len(ids))
                block = canonical(reader[np.arange(first, last)], last - first, 768)
                for offset, vector in enumerate(block):
                    fingerprints[first + offset, 0] = np.void(digest(vector))
            grouped = _view(fingerprints, reader, ids, None, digest)
            classes = grouped['unique_output_addresses'] + sum(int(k) - 1 for k in grouped['duplicate_group_distinct_sources'])
            path = out / 'retained' / (role + '-source-equivalence.json')
            write(path, bundle(path.with_suffix('.npz'), dict(source_equivalence_classes=classes,
                duplicate_records_beyond_one_per_class=len(ids) - classes, **grouped,
                scope='All768 canonical coordinates. Hash buckets are checked using exact numeric source equality; signed zeros are equal.')))
            results[role + '-source-equivalence'] = bind(path)
            del fingerprints, grouped
            normalized = {key: np.concatenate([array(prepared['normalized'][r][key]) for r in roles])
                          for key in ('h', 'yhat', 'root')}
            for key in ('h', 'yhat', 'root'):
                publish(role + '-' + key, normalized[key], reader, ids,
                        extra=dict(source=[prepared['normalized'][r][key] for r in roles]))
            publish(role + '-frozen-placement-input20', np.c_[normalized['yhat'], normalized['h'], normalized['root']], reader, ids)
            core = np.concatenate([array(prepared['routes'][r]['core']) for r in roles]).astype(np.int64)
            aux = np.concatenate([array(prepared['routes'][r]['auxiliary_TON']) for r in roles]).astype(np.int64)
            for name in sorted(expected):
                arm = name[0]
                placed = np.concatenate([array(projection['coordinates'][name][r]) for r in roles])
                views = [core] if arm == 'B' else [core, aux[:, ('T', 'O').index(arm)]]
                all_rows, all_views, all_coordinates = [], [], []
                for slot, view in enumerate(views):
                    rows = np.flatnonzero(view >= 0)
                    all_rows.append(rows)
                    all_views.append(view[rows])
                    all_coordinates.append(placed[rows, slot])
                rows, view, coordinates = np.concatenate(all_rows), np.concatenate(all_views), np.concatenate(all_coordinates)
                selected = SubsetRows(reader, rows)
                try:
                    metadata = dict(model=projection['models'][name], coordinates=[projection['coordinates'][name][r] for r in roles],
                        original_role_rows=len(ids), eligible_core_rows=len(all_rows[0]),
                        eligible_auxiliary_rows=0 if arm == 'B' else len(all_rows[1]),
                        policy='Complete union of eligible core/auxiliary occurrences; no inactive placeholders. Same-source repeats across views are retained but are not distinct-source collisions.')
                    publish(role + '-' + name + '-output2', coordinates, selected, ids[rows], view, metadata)
                    tokens = model_states[name]['model']['tokens'].numpy()
                    context = np.c_[tokens[0, view // 16], tokens[1, view % 16]]
                    neural_input = np.c_[normalized['yhat'][rows], normalized['h'][rows], context]
                    publish(role + '-' + name + '-neural-input34', neural_input, selected, ids[rows], view,
                            dict(model=projection['models'][name], definition='Actual stored FP32[yhat2,h16,tokens16] concatenation.'))
                    placement_input = np.c_[neural_input, normalized['root'][rows]]
                    publish(role + '-' + name + '-placement-input36', placement_input, selected, ids[rows], view,
                            dict(model=projection['models'][name], definition='Actual neural input plus frozen2D root added after the residual.'))
                    del context, neural_input, placement_input
                finally:
                    selected.close()
                del placed, rows, view, coordinates, all_rows, all_views, all_coordinates
                gc.collect()
        finally:
            reader.close()
        gc.collect()
    return dict(inventories=results, scientific=spec['scientific'], preparation=spec['preparation_result'],
        projection=spec['projection_result'], policy=POLICY,
        scope='Complete training1M, clean reference1M and clean query4096 populations separately, plus the required combined query-then-reference population. All B/T/O heads at16384/65536; all eligible core/auxiliary occurrences in actual named frames. Exact signed-zero numeric equality and verified canonical source classes; no near-collision, global injectivity or generalization claim.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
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
