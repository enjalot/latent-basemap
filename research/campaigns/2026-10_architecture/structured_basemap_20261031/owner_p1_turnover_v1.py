"""Root-to-named-view neighbor turnover from the original saved top15 IDs."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle


def describe(x):
    x = np.asarray(x, np.float64)
    return dict(count=len(x), mean=float(x.mean()) if len(x) else None,
                quantiles=np.quantile(x, [0, .05, .5, .95, 1]).tolist() if len(x) else None)


def run(spec, out):
    scoring = read(checked(spec['scoring']))
    records = {}
    for panel, binding in spec['profile_bindings'].items():
        producer = read(checked(binding))['result']
        profiles = producer['profiles']
        root_binding = profiles['root-all--'+panel]['profile']
        root = unbundle(root_binding)
        n = len(root['coverage'])
        for definition in scoring['maps']:
            name = definition['id']+'--'+panel
            other_binding = profiles[name]['profile']
            other = unbundle(other_binding)
            if root['source_truth_identity'] != other['source_truth_identity'] or len(other['coverage']) != n:
                raise ValueError('Original population/target identity differs')
            for key in ('inherited_root_region', 'source_radius_quartile', 'source_boundary_multiple'):
                if not np.array_equal(root[key], other[key]):
                    raise ValueError('Frozen cohort differs: '+key)
            old = root['map_top15_reference_ids']
            new = other['map_top15_reference_ids']
            old_count = (old >= 0).sum(1)
            new_count = (new >= 0).sum(1)
            shared = np.zeros(n, np.int64)
            for row in range(n):
                a, b = old[row][old[row] >= 0], new[row][new[row] >= 0]
                if len(np.unique(a)) != len(a) or len(np.unique(b)) != len(b):
                    raise AssertionError('Repeated stable ID in saved top15')
                shared[row] = len(np.intersect1d(a, b))
            union = old_count+new_count-shared
            fraction = np.full(n, np.nan)
            valid = old_count > 0
            fraction[valid] = shared[valid]/old_count[valid]
            jaccard = np.full(n, np.nan)
            jaccard[union > 0] = shared[union > 0]/union[union > 0]
            masks = {'all': np.ones(n, bool), 'source_boundary_single': ~root['source_boundary_multiple'],
                     'source_boundary_multiple': root['source_boundary_multiple']}
            masks.update({f'source_radius_q{i}': root['source_radius_quartile'] == i for i in np.unique(root['source_radius_quartile'])})
            masks.update({f'root_region_{i}': root['inherited_root_region'] == i for i in np.unique(root['inherited_root_region'])})
            values = dict(root_count=old_count, detail_count=new_count, shared_count=shared,
                          root_disappearing=old_count-shared, detail_appearing=new_count-shared,
                          retained_root_fraction=fraction, turnover_root_fraction=1-fraction,
                          neighbor_jaccard=jaccard)
            summaries = {key: dict(queries=int(mask.sum()), values={k: describe(v[mask]) for k, v in values.items()})
                         for key, mask in masks.items()}
            folder = out/'retained'/name
            folder.mkdir()
            write(folder/'turnover.json', bundle(folder/'turnover.npz', values))
            records[name] = dict(root_profile=root_binding, target_profile=other_binding, definition=definition,
                                  arrays=bind(folder/'turnover.json'), cohorts=summaries,
                                  empty_root_neighbor_queries=int((old_count == 0).sum()),
                                  empty_union_queries=int((union == 0).sum()))
        write(out/'progress.json', dict(completed_panels=list({v.split('--')[-1] for v in records}), cases=len(records)))
    if len(records) != 60:
        raise ValueError('All20 maps on the original3 panels required')
    return dict(scientific=spec['scientific'], scoring=spec['scoring'], cases=records,
                scope='Descriptive saved stable-ID top15 set comparison between original full root and each displayed map/filter on exactly the same query/reference/truth role. Complete finite-panel distributions, not a new gate or source-quality contrast. Stable-ID tie selection is not fractional-tie invariant. Root-to-chart coordinate displacement remains N/A across independent frames; this measures neighbor turnover, appearance and disappearance only. No smooth-seam, viewport-selector, uncertainty over fits or promotion claim.')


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
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
                                     scientific_rejection=False, elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
