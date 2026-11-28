"""Saved-profile paired tails, with explicit joint-finite populations."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle
from .owner_density_profiles_v1 import extended_summary


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    guard = threadpool_limits(1)
    try:
        science = read(checked(spec['scientific']))
        source = read(checked(spec['profiles_result']))['result']
        profiles = {k: unbundle(v['profile']) for k, v in source['profiles'].items()}
        cohorts = unbundle(source['frozen_cohorts'])
        masks = {k: v for k, v in cohorts.items()
                 if isinstance(v, np.ndarray) and v.dtype == bool and v.shape == (2048,)}
        records = {}
        # All seven simple contrasts, declared before the source outcomes.
        contrasts = []
        for arm in ('H3', 'H4'):
            for mode in ('current', 'fixed1M'):
                contrasts.append((f'{arm}-{mode}-4M-minus-1M',
                                  f'{arm}-u81920--clean4000000--{mode}',
                                  f'{arm}-u81920--clean1000000--current'))
        for tier, mode in ((1000000, 'current'), (4000000, 'current'), (4000000, 'fixed1M')):
            contrasts.append((f'H3-minus-H4-{tier}-{mode}',
                              f'H3-u81920--clean{tier}--{mode}',
                              f'H4-u81920--clean{tier}--{mode}'))
        for name, plus, minus in contrasts:
            a, b = profiles[plus], profiles[minus]
            arrays = {}
            for target in range(2):
                av, bv = a['inverse_budget_50_90'][:, target], b['inverse_budget_50_90'][:, target]
                joint = np.isfinite(av) & np.isfinite(bv)
                delta = np.full(2048, np.nan)
                delta[joint] = av[joint] - bv[joint]
                arrays[f'inverse{target}_joint_finite'] = joint
                arrays[f'inverse{target}_paired_delta'] = delta
            severity = ('map_top15_source_mean_squared_distance', 'map_top15_source_excess', 'map_top15_source_mean_ratio')
            for key in severity:
                joint = np.isfinite(a[key]) & np.isfinite(b[key])
                delta = np.full(2048, np.nan)
                delta[joint] = a[key][joint] - b[key][joint]
                arrays[key + '_joint_defined'] = joint
                arrays[key + '_paired_delta'] = delta
            populations = {}
            for label, mask in masks.items():
                detail = dict(queries=int(mask.sum()), inverse={})
                for target, label_target in enumerate(('50', '90')):
                    av, bv = a['inverse_budget_50_90'][mask, target], b['inverse_budget_50_90'][mask, target]
                    af, bf = np.isfinite(av), np.isfinite(bv)
                    joint = af & bf
                    detail['inverse'][label_target] = dict(
                        both_attainable=int(joint.sum()),
                        became_attainable=int((af & ~bf).sum()),
                        became_unattainable=int((~af & bf).sum()),
                        both_unattainable=int((~af & ~bf).sum()),
                        undefined_either=int((np.isnan(av) | np.isnan(bv)).sum()),
                        joint_finite_plus=extended_summary(av[joint]),
                        joint_finite_minus=extended_summary(bv[joint]),
                        joint_finite_paired_delta=extended_summary(av[joint] - bv[joint]),
                        full_population_plus=extended_summary(av),
                        full_population_minus=extended_summary(bv))
                detail['severity'] = {key: dict(
                    jointly_defined=int(arrays[key + '_joint_defined'][mask].sum()),
                    undefined_either=int((~arrays[key + '_joint_defined'][mask]).sum()),
                    paired_delta=extended_summary(arrays[key + '_paired_delta'][mask])) for key in severity}
                populations[label] = detail
            folder = out / 'retained' / name
            folder.mkdir()
            write(folder / 'arrays.json', bundle(folder / 'arrays.npz', arrays))
            write(folder / 'summary.json', dict(plus=plus, minus=minus, populations=populations,
                  interpretation='Descriptive paired summaries on fixed exposed development families. Joint-finite deltas are conditional on that explicitly counted subset; full-population infinities remain in separate distributions. No new confidence interval, gate, or fit inference.'))
            records[name] = dict(arrays=bind(folder / 'arrays.json'), summary=bind(folder / 'summary.json'))
        write(out / 'result.json', dict(status='complete', result=dict(contrasts=records,
              cohort_count=len(masks), scientific=spec['scientific'], profiles=spec['profiles_result'],
              scope='Seven originally declared simple contrasts, inverse50/90 transitions and joint-finite paired inverse/severity summaries. Registered simultaneous uncertainty remains a separate existing result.'),
              elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
              scientific_rejection=False, elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
