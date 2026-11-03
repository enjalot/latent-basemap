"""Complete M4's original descriptive overview-owner boundary diagnostic."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_m4_diagnostics_v2 import array, quantiles
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    guard = threadpool_limits(1)
    try:
        source = read(checked(spec['source_result']))['result']
        projection = read(checked(spec['projection_binding']))['result']
        qo = array(projection['owners']['query'])
        ro_all = array(projection['owners']['reference'])
        qi = array(source['roles']['query']['ids'])
        ri_all = array(source['roles']['reference']['ids'])
        qf = array(source['roles']['query']['families'])
        rf_all = array(source['roles']['reference']['families'])
        cases = {}
        for tier, binding in spec['profile_bindings'].items():
            tier = int(tier)
            record = read(checked(binding))['result']
            if record['references'] != tier or record['truth_scope'] != 'current_reference':
                raise ValueError('Original current-reference tiers required')
            root = unbundle(record['profiles']['F0-all']['profile'])
            local = unbundle(record['profiles']['F0-filter']['profile'])
            ro, ri, rf = ro_all[:tier], ri_all[:tier], rf_all[:tier]
            pos = root['map_top15_reference_positions']
            ids = root['map_top15_reference_ids']
            count = root['map_top15_returned_count']
            if pos.shape != (len(qi), 15) or not np.all(count == 15):
                raise ValueError('Original complete stable-ID top15 required')
            if np.any(pos < 0) or np.any(pos >= tier) or not np.array_equal(ri[pos], ids):
                raise ValueError('Saved reference positions/IDs disagree')
            if np.any(ids == qi[:, None]) or np.any(rf[pos] == qf[:, None]):
                raise ValueError('Saved overview neighbors violate original exclusions')
            if not np.array_equal(root['owner'], qo) or not np.array_equal(local['owner'], qo):
                raise ValueError('Frozen owner assignments disagree')
            if not np.array_equal(root['boundary'], local['boundary']):
                raise ValueError('Frozen boundary cohort differs')
            crossed = ro[pos] != qo[:, None]
            values = dict(query_ids=qi, owner=qo, boundary=root['boundary'],
                          overview_neighbor_crossings=crossed.sum(1),
                          overview_neighbor_crossing_fraction=crossed.mean(1),
                          source_neighbor_crossing_fraction=local['excluded_mass'],
                          overview_top15_ids=ids, overview_top15_owners=ro[pos],
                          overview_selected_distance15=root['map_top15_distance_squared'][:, -1])
            masks = dict(all=np.ones(len(qi), bool), **{
                'training-frozen-boundary': root['boundary'],
                'training-frozen-interior': ~root['boundary']})
            masks.update({'owner' + str(c): qo == c for c in range(16)})
            summaries = {}
            for name, mask in masks.items():
                summaries[name] = dict(
                    queries=int(mask.sum()),
                    queries_with_overview_crossing=int((crossed[mask].sum(1) > 0).sum()),
                    overview_crossing_incidences=int(crossed[mask].sum()),
                    overview_neighbor_incidences=int(mask.sum()) * 15,
                    distributions={key: quantiles(values[key][mask]) for key in (
                        'overview_neighbor_crossings', 'overview_neighbor_crossing_fraction',
                        'source_neighbor_crossing_fraction')})
            dest = out / 'retained' / (str(tier) + '-crossings.json')
            write(dest, bundle(dest.with_suffix('.npz'), values))
            cases[str(tier)] = dict(arrays=bind(dest), cohorts=summaries,
                original_profiles=binding, overview_profile=record['profiles']['F0-all']['profile'],
                source_crossings_profile=record['profiles']['F0-filter']['profile'])
        write(out / 'result.json', dict(status='complete', result=dict(cases=cases,
            scientific=spec['scientific'], completion_objection='M4-FINAL-01',
            definition='Fraction of the saved unfiltered F0 overview top15 reference IDs whose fixed owner differs from the query owner. Same original4096 queries and current65536/262144 reference prefixes. Source-neighbor crossing is separately the exact fractional source15 mass excluded by the owner partition.',
            tie_scope='Overview uses the existing deterministic stable-ID selected top15, not fractional tied-neighbor quality. The saved15 alone do not authenticate complete cutoff-tie blocks; no tie-invariant crossing claim. Source fractions preserve the original full-boundary fractional truth.',
            scope='Original descriptive endpoint on saved maps; no fit, new selector, gate, primary outcome or new population. Cohorts use the existing training-frozen owner/boundary definitions. Finite-panel descriptive distributions, no fresh confirmation or population-general uncertainty.',
            fixed_original_target_panel='Not an additional overview geometry case: it uses the same262144 reference coordinates and identical F0 map. Its source target differs and remains in the original fixed-target quality report.'),
            elapsed_seconds=time.monotonic() - start))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic() - start))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
