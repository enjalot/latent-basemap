"""Resolve original registered future producers before saved-model consumers."""
from pathlib import Path
import importlib
import sys
import time
import traceback
from threadpoolctl import threadpool_limits
from .durable_common import read, write
from .owner_p1r3_fit_v1 import resolve_producers


MODULES = dict(profiles='owner_m2_spill_profiles_v3', cohorts='owner_m2_spill_cohorts_v1',
               uncertainty='owner_m2_spill_uncertainty_v1', index='owner_m2_spill_index_v1')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    guard = threadpool_limits(1)
    started = time.monotonic()
    try:
        resolve_producers(spec)
        producers = {field: spec[field] for field in spec.get('producer_ids', {})}
        for field in ('projection_result', 'fit_result', 'preparation_result'):
            if isinstance(spec.get(field), dict):
                spec[field] = spec[field]['path']
        module = importlib.import_module('.' + MODULES[spec['consumer']], __package__)
        result = module.run(spec, out)
        write(out / 'result.json', dict(status='complete', result=result, resolved_producers=producers,
            elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
