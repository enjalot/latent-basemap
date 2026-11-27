"""Frozen source/membership/duplicate cohorts and complete R3 profile tails."""
from pathlib import Path
import gc
import resource
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle
from .owner_r4_assets_v1 import save_array
from .owner_m2_profiles_v1 import cohort_masks, summarize, scalar_summary


def array(binding):
    return np.load(checked(binding), allow_pickle=False)


def duplicate_groups(values):
    values = np.array(values, dtype=np.float32, order='C', copy=True)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError('Finite canonical FP32 rows required')
    values[values == 0] = np.float32(0)
    address = values.view(np.dtype((np.void, values.dtype.itemsize*values.shape[1]))).ravel()
    unique, inverse, count = np.unique(address, return_inverse=True, return_counts=True)
    return inverse.astype(np.int32), count.astype(np.int32)


def qualification():
    values = np.array([[0., 1], [-0., 1], [2, 1], [2, 1], [2, 3]], np.float32)
    groups, counts = duplicate_groups(values)
    actual = counts[groups] > 1
    if not np.array_equal(actual, [True, True, True, True, False]) or groups[0] != groups[1]:
        raise AssertionError('Signed-zero and exact equality fixture differs')
    return dict(passed=True, signed_zero_equal=True, exact_FP32_values=True,
                scope='No ID jitter, approximate grouping or digest collision assumption')


def run(spec, out):
    qualified = qualification()
    scored = read(checked(spec['profiles_binding']))['result']
    prepared = read(checked(scored['preparation']))['result']
    truth = unbundle(read(checked(scored['source_truth']))['result']['truth'])
    inherited = read(checked(spec['inherited_cohorts']))['result']
    routes = unbundle(read(checked(scored['route_mechanism']))['result']['arrays'])
    if scored['scientific'] != spec['scientific']:
        raise ValueError('Original R3 identity differs')
    profile = unbundle(scored['profiles']['root-all']['profile'])
    masks = cohort_masks(profile, truth, inherited)
    frozen = prepared['frozen_cohorts']
    query = {key: array(value) for key, value in prepared['routes']['query'].items()}
    gamma, core = query['gamma'], query['core']
    finite = np.isfinite(gamma)
    cuts = np.array([frozen['gamma_training_quantiles'][str(p)] for p in (.1, .25, .5, .75, .9)])
    bins = np.searchsorted(cuts, gamma, side='right')
    masks.update({f'gamma_bin{i}': finite & (bins == i) for i in range(6)})
    masks.update(gamma_no_bisector=np.isposinf(gamma), gamma_boundary=finite & (gamma < cuts[0]),
                 gamma_exact_tie=gamma == 0,
                 gamma_near_tie=(gamma > 0) & (gamma <= frozen['gamma_near_tie_absolute']),
                 root_fallback=core < 0, active_core=core >= 0,
                 activated=query['activated'], not_activated=~query['activated'])
    core_counts = array(prepared['core_registry']['rows'])
    masks['rare_core_view'] = (core >= 0) & (core_counts[core.clip(0)] <= frozen['rare_active_view_core_count'])
    for column, arm in enumerate(('T', 'O', 'N')):
        score, gap = query['chosen_score_TON'][:, column], query['runner_gap_TON'][:, column]
        available = query['auxiliary_TON'][:, column] >= 0
        finite_score = available & np.isfinite(score)
        cut = frozen['high_auxiliary_score_cutoffs'][arm]
        masks.update({arm+'_auxiliary_available': available, arm+'_auxiliary_unavailable': ~available,
                      arm+'_high_auxiliary_score': finite_score & (score > cut['0.95']),
                      arm+'_extreme_auxiliary_score': finite_score & (score > cut['0.99']),
                      arm+'_auxiliary_exact_tie': available & (gap == 0),
                      arm+'_auxiliary_near_tie': available & (gap > 0) &
                          (gap <= frozen['auxiliary_relative_near_tie']*np.maximum(1., np.abs(score)))})
    for arm in ('B', 'T', 'O', 'N'):
        load = routes[arm+'_eligible_reference_count']/1000000
        cut = frozen['training_payload'][arm]['selected_load_fraction']['quantiles']
        masks[arm+'_high_selected_load'] = load > cut['0.95']
        masks[arm+'_extreme_selected_load'] = load > cut['0.99']

    duplicate = {}
    for population, roles in [('train', ['train']), ('query_reference', ['query', 'reference'])]:
        h = np.concatenate([array(prepared['normalized'][role]['h']) for role in roles])
        y = np.concatenate([array(prepared['normalized'][role]['root']) for role in roles])
        n = len(h)
        duplicate[population] = {}
        for label, values in [('h16', h), ('y02', y), ('joint18', np.c_[h, y])]:
            groups, counts = duplicate_groups(values)
            per_row = counts[groups]
            record = dict(rows=n, unique_values=len(counts), duplicate_groups=int((counts > 1).sum()),
                          duplicate_rows=int((per_row > 1).sum()),
                          repeated_rows_beyond_one=int((counts-1).sum()),
                          maximum_multiplicity=int(counts.max()),
                          inverse_groups=save_array(out/'retained'/f'{population}-{label}-groups.npy', groups),
                          group_counts=save_array(out/'retained'/f'{population}-{label}-counts.npy', counts))
            if population == 'query_reference':
                masks['duplicate_'+label] = per_row[:4096] > 1
                record.update(query_duplicate_rows=int((per_row[:4096] > 1).sum()),
                              reference_duplicate_rows=int((per_row[4096:] > 1).sum()))
            duplicate[population][label] = record
            write(out/'progress.json', dict(duplicate_populations=duplicate))
        del h, y, values, groups, counts, per_row
        gc.collect()

    if any(np.asarray(mask).shape != (4096,) for mask in masks.values()):
        raise ValueError('Cohort rows differ from original query roster')
    destination = out/'retained/query-masks.json'
    write(destination, bundle(destination.with_suffix('.npz'), masks))
    tails = {}
    for name, rec in scored['profiles'].items():
        profile = unbundle(rec['profile'])
        path = out/'retained'/(name+'-tails.json')
        write(path, dict(profile=rec['profile'], summaries=summarize(profile, masks),
                         scope='All original scalar/six-budget/inverse distributions; fixed cohorts; no selection'))
        tails[name] = bind(path)
        write(out/'progress.json', dict(complete_tail_profiles=list(tails)))
    inventory = {}
    for role in ('train', 'reference', 'query', 'calibration'):
        raw = array(prepared['routes'][role]['raw_owner'])
        own = array(prepared['routes'][role]['core'])
        inventory[role] = dict(rows=len(raw), raw_owner_counts=np.bincount(raw, minlength=256).tolist(),
                               active_core_counts=np.bincount(own[own >= 0], minlength=256).tolist(),
                               inactive_root_fallback=int((own < 0).sum()))
    return dict(scientific=spec['scientific'], preparation=scored['preparation'],
                profiles=spec['profiles_binding'], inherited_cohorts=spec['inherited_cohorts'],
                query_masks=bind(destination), counts={name: int(mask.sum()) for name, mask in masks.items()},
                fixed_training_cutoffs=frozen, duplicate_inputs=duplicate, view_inventory=inventory,
                tails=tails, qualification=qualified,
                host_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                scope='Original source-only R2 cohorts plus predeclared R3 training thresholds and exact duplicate-input groups. Duplicate grouping is within train and within combined query/reference, signed-zero equal. These are exact input multiplicities, not source-distinct learned collapse or a universality certificate. Actual head coordinate collision consumer remains separate. No inherited H0/depth/ancestor labels or outcome-driven cutoffs.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    guard = threadpool_limits(1)
    begun = time.monotonic()
    try:
        result = run(spec, out)
        write(out/'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
                                     scientific_rejection=False, elapsed_seconds=time.monotonic()-begun))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
