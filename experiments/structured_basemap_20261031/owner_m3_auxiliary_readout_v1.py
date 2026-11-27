"""Publish saved original M3 auxiliary means; no rescoring or fitting."""
from pathlib import Path
import hashlib
import sys
import time
import traceback

from .durable_common import bind, checked, read, write
from .owner_m3_final_projection_v1 import completed


def run(spec, out, np):
    records = {}
    metric_order = ['Q_NX', 'R_NX', 'trustworthiness', 'continuity']
    for dataset in ('openalex', 'monet'):
        producer, producer_binding = completed(**spec['producers'][dataset])
        if producer['dataset'] != dataset:
            raise ValueError('Original auxiliary dataset differs')
        for name, item in producer['records'].items():
            descriptor = read(checked(item['metrics']))
            if descriptor['metadata']['metric_order'] != metric_order:
                raise ValueError('Original auxiliary metric order differs')
            arrays = {}
            with np.load(checked(descriptor['array_archive']), allow_pickle=False) as saved:
                for key in ('ks', 'mean', 'source_tied_adjacent_pairs', 'map_tied_adjacent_pairs'):
                    value = saved[key]
                    expected = descriptor['arrays'][key]
                    if (str(value.dtype) != expected['dtype']
                            or list(value.shape) != expected['shape']
                            or hashlib.sha256(value.tobytes(order='C')).hexdigest() != expected['sha256']):
                        raise ValueError('Saved auxiliary array identity differs: '+key)
                    arrays[key] = value
            if arrays['ks'].tolist() != [15, 50, 100, 250, 500] or arrays['mean'].shape != (5, 4):
                raise ValueError('Original K/mean roster differs')
            if not np.isfinite(arrays['mean']).all():
                raise ValueError('Nonfinite saved auxiliary mean')
            ties = {}
            for label in ('source', 'map'):
                values = arrays[label+'_tied_adjacent_pairs']
                if values.shape != (2048,) or (values < 0).any():
                    raise ValueError('Original per-row tie roster differs')
                ties[label] = dict(rows=2048, rows_with_ties=int((values > 0).sum()),
                    adjacent_pairs_total=int(values.sum()), maximum_per_row=int(values.max()))
            records[name] = dict(dataset=dataset, producer=producer_binding,
                source=producer['source'], source_distance=producer['source_distance'],
                source_distance_reuse=producer['source_distance_reuse'],
                model=item['model'], projection=item['projection'],
                saved_metrics=item['metrics'], array_archive=descriptor['array_archive'],
                ks=arrays['ks'].tolist(), metric_order=metric_order,
                means=arrays['mean'].tolist(), ties=ties)
    expected = {dataset+'-'+arm for dataset in ('openalex', 'monet')
                for arm in ('O6', 'A2', 'M256', 'F0')}
    if set(records) != expected:
        raise ValueError('Original eight-map auxiliary roster incomplete')
    return dict(records=records, scientific=spec['scientific'],
        scope='Literal saved 5x4 auxiliary means and per-row adjacent-tie count summaries. '
              'Original2048 calibration rows per source; stable(distance,ID), K15/50/100/250/500. '
              'Not full1M fractional recall, a utility gate or an uncertainty interval. '
              'F0 retains its inherited4M support and longer training; not a matched control.',
        numerical_recomputation='No distances, neighborhoods, fit, evaluation or selection repeated. '
                                'Means copied exactly; only saved tie counters summarized.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    start = time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np, torch, guard = environment(spec)
        result = run(spec, out, np)
        write(out/'result.json', dict(status='complete', result=result,
                                      elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc),
            traceback=traceback.format_exc(), scientific_rejection=False,
            elapsed_seconds=time.monotonic()-start))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
