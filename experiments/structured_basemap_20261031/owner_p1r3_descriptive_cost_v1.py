"""Synthetic full-roster CPU cost through the actual descriptive consumer."""
from pathlib import Path
import gc
import os
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_p1r3_descriptive_uncertainty_v1 import cohort_masks, comparison_roster, process_chunk, gzip_write


def run(spec, out):
    roster = read(checked(spec['consumer_roster']))
    rng = np.random.Generator(np.random.PCG64(271028))
    observations = []
    names = ['coverage', 'recall-B15', 'conditional_recall-B15', 'eligible_reference_count',
             'inverse50', 'map_top15_source_excess']
    for panel, n in [('clean', 2048), ('fitted', 512)]:
        ids = np.arange(n, dtype=np.int64)
        counts = np.empty((512, n), np.uint16)
        for row in range(len(counts)):
            draws = rng.integers(0, n, size=n, dtype=np.int64)
            counts[row] = np.bincount(draws, minlength=n)
        original = np.ones((1, n), np.uint16)
        definitions = [d for d in roster['profiles'] if d['panel'] == panel]
        contrasts = comparison_roster(roster['profiles'], panel)
        values, masks = {}, {}
        for index, definition in enumerate(definitions):
            ident = definition['profile_id']
            base = dict(query_ids=ids, query_families=ids, source_radius_quartile=ids % 4,
                        support_distance_quartile=(ids // 4) % 4, family_size_bin=(ids // 16) % 4)
            if definition['routing'] is not None:
                route = definition['routing']
                offset = (0 if route['arm'] == 'beta0' else 3) + (1 if route['updates'] == 20480 else 0)
                base['own_leaf'] = 15 + (ids + offset) % 16
            masks[ident] = cohort_masks(base, ids % 4 == 0)
            values[ident] = {'coverage': rng.uniform(size=n),
                'recall-B15': np.where(rng.uniform(size=n) < .5, 0., rng.uniform(size=n)),
                'conditional_recall-B15': np.where(rng.uniform(size=n) < .2, np.nan, rng.uniform(size=n)),
                'eligible_reference_count': rng.integers(1, 1000001, size=n).astype(float),
                'inverse50': np.where(rng.uniform(size=n) < .3, np.inf, rng.integers(0, 1000001, size=n).astype(float)),
                'map_top15_source_excess': rng.normal(size=n)}
        cohorts = sorted({k for entry in masks.values() for k in entry})
        for metric in names:
            for cohort in cohorts:
                started = time.process_time()
                absolute, paired, computations = process_chunk(values, masks, contrasts, ids, ids,
                    counts, original, metric, cohort, {})
                calculation_seconds = time.process_time() - started
                path = out / 'scratch/chunk.json.gz'
                gzip_write(path, dict(panel=panel, metric=metric, cohort=cohort, absolute=absolute, paired=paired))
                artifact = dict(binding=bind(path), bytes=path.stat().st_size)
                path.unlink()
                seconds = time.process_time() - started
                observations.append(dict(panel=panel, queries=n, metric=metric, cohort=cohort,
                    draws=512, profiles=len(absolute), contrasts=len(paired), bootstrap_vectors=computations,
                    calculation_CPU_seconds=calculation_seconds, complete_chunk_CPU_seconds=seconds,
                    disposable_chunk=artifact, disposable_chunk_retired=True))
                write(out / 'progress.json', dict(completed_chunks=len(observations), required_chunks=372,
                    latest_panel=panel, latest_metric=metric, latest_cohort=cohort))
                del absolute, paired
                gc.collect()
    write(out / 'retained/complete-chunk-timings.json', observations)
    return dict(completed=True, synthetic_profiles_each_panel=49, original_quality_contrasts_each_panel=112,
        measured_draws=512, original_production_draws=32768, metric_types=names,
        observations=bind(out / 'retained/complete-chunk-timings.json'),
        scope='Actual complete statistical consumer path over synthetic full-query-size panels with all31 cohort names,49profile identities and112paired contrast definitions. Full-data families/protected outcomes/models are not read. E-only quantities and final metadata must be added to the complete forecast. No scientific gate changed.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    guard = threadpool_limits(1)
    started = time.monotonic()
    try:
        write(out / 'result.json', dict(status='complete', result=run(spec, out), elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), scientific_rejection=False,
                                       elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
