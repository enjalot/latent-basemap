"""All saved P3 state populations: exact display, hidden and full-state collisions."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .architecture_collisions_v1 import _view, digest, POLICY
from .owner_r4_truth_v1 import bundle


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    start = time.monotonic()
    guard = threadpool_limits(1)
    source = states = None
    try:
        projection = read(spec['projection_result'])['result']
        evaluation = read(checked(spec['evaluation_source']))['result']
        results = {}
        for role in ('dev', 'calibration', 'reference'):
            identity = evaluation['roles'][role]
            source = np.load(checked(identity['canonical_parent']), mmap_mode='r', allow_pickle=False)
            ids = np.load(checked(identity['ids']), allow_pickle=False)
            n = identity['rows']
            if source.shape != (n, 768) or source.dtype != np.float32 or ids.shape != (n,) or ids.dtype.kind not in 'iu' or len(np.unique(ids)) != n:
                raise ValueError('Complete canonical source population and ordered unique IDs required')
            for name, binding in projection['projections'][role]['states'].items():
                states = np.load(checked(binding), mmap_mode='r', allow_pickle=False)
                if states.shape != (n, 35) or states.dtype != np.float32 or not np.isfinite(states).all():
                    raise ValueError('Finite full35 saved P3 population required')
                for view, columns in [('display3', slice(32, 35)), ('hidden32', slice(0, 32)), ('state35', slice(0, 35))]:
                    tick = time.monotonic()
                    # Reuse the exact generic grouping algorithm. The older
                    # public wrapper only admits 2/3/32 dimensions; validation
                    # above explicitly extends its input domain to full35.
                    record = _view(states[:, columns], source, ids, None, digest)
                    key = role + '-' + name + '-' + view
                    json_path = out/'retained'/(key+'.json')
                    write(json_path, bundle(out/'retained'/(key+'.npz'), record))
                    results[key] = dict(result=bind(json_path), role=role, view=view, rows=n,
                        state=binding, source_population=identity, seconds=time.monotonic()-tick)
                    write(out/'progress.json', dict(completed=list(results), elapsed_seconds=time.monotonic()-start))
                states._mmap.close()
                states = None
            source._mmap.close()
            source = None
        write(out/'result.json', dict(status='complete', result=dict(collisions=results,
            projection=bind(spec['projection_result']), scientific=spec['scientific'], policy=POLICY,
            scope='Every saved ordinary, path, clamp and continued population: dev4096, calibration128, reference1M; display3, hidden32 and complete35D state. Exact numeric equality, signed zero canonicalization, source-hash ties verified against all768 source coordinates. No sampled or omitted large groups. Full35 is a state diagnostic, not a display or application dimension. No promotion gate.'),
            elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic()-start))
        raise
    finally:
        for value in (source, states):
            if getattr(value, '_mmap', None) is not None:
                value._mmap.close()


if __name__ == '__main__':
    main(sys.argv[1])
