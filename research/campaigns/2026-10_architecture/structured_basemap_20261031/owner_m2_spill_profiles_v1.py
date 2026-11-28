"""Exact default-view profiles for overlapping memberships without mixed frames."""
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
from .architecture_profiles_v1 import subset_truth, score_from_rank
from .architecture_compact_windows_v1 import point_window_rank
from .architecture_inverse_v1 import inverse_mass_thresholds
from .architecture_tail_profiles_v1 import source_excess
from .owner_m4_truth_v1 import Rows

TARGET_KEYS = ('rank_strictly_closer', 'rank_tie_count', 'rank_min_one_based', 'rank_max_one_based')
STATIC_ARRAYS = ('truth_offsets', 'truth_ids', 'truth_weights', 'budgets', 'budget_labels', 'scaled_fractions')


def base_profile(qm, rm, qi, ri, qf, rf, truth):
    rank = point_window_rank(qm, rm, qi, ri, truth, query_families=qf, reference_families=rf)
    return score_from_rank(qi, ri, truth, rank, query_families=qf,
                           reference_families=rf, budget_rounding_rule='half_up')


def overlap_profile(base, qm, core_rm, aux_rm, qi, ri, qf, rf, truth, qc, rc, ra,
                    checkpoint=None, backend=point_window_rank):
    """Each query gets one view; references in that view use its exact head."""
    result = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in base.items()}
    n = len(qi)
    for view in np.unique(qc):
        if view < 0:
            continue  # Only declared root fallback keeps base's full population.
        selected = np.flatnonzero(qc == view)
        sub, flat = subset_truth(truth, selected, qi[selected])
        member = (rc == view) | (ra == view)
        # All other coordinates remain finite placeholders and never compete.
        rm = core_rm.copy()
        spilled = ra == view
        if aux_rm is not None:
            rm[spilled] = aux_rm[spilled]
        reference_chart = np.where(member, int(view), -999).astype(np.int64)
        query_chart = np.full(len(selected), int(view), np.int64)
        args = dict(query_families=qf[selected], reference_families=rf,
                    query_charts=query_chart, reference_charts=reference_chart)
        rank = backend(qm[selected], rm, qi[selected], ri, sub, **args)
        part = score_from_rank(qi[selected], ri, sub, rank, **args, budget_rounding_rule='half_up')
        for key, value in result.items():
            if key in TARGET_KEYS:
                value[flat] = part[key]
            elif key not in STATIC_ARRAYS and isinstance(value, np.ndarray) and value.ndim and value.shape[0] == n:
                value[selected] = part[key]
        if checkpoint:
            checkpoint(int(view), len(selected))
    result['selected_core_view'] = qc.copy()
    result['map_rank_backend'] = 'exact-overlap-single-selected-view/query-composition-v1'
    return result


def qualify():
    """Same-point duplicates/ties/self/family/fallback against full-population ranks."""
    from .architecture_truth_v1 import build_truth
    from .architecture_profiles_v1 import point_window_rank as full_rank
    rng = np.random.Generator(np.random.PCG64(119))
    ri = np.arange(128, dtype=np.int64)
    qi = np.r_[np.arange(3), np.arange(1000, 1016)].astype(np.int64)
    rf = ri // 2
    qf = np.r_[rf[:3], np.arange(2000, 2016)].astype(np.int64)
    sr = rng.integers(-2, 3, (128, 4)).astype(np.float32)
    sq = np.r_[sr[:3], rng.integers(-2, 3, (16, 4))].astype(np.float32)
    truth = build_truth(sq, sr, qi, ri, qf, rf, provenance={'fixture': 'M2R3 overlap'},
                        query_batch_rows=19, reference_chunk_rows=128, maximum_tied_entries=10000)
    rootr = sr[:, :2].copy()
    rootq = sq[:, :2].copy()
    rc = ri % 5
    qc = np.r_[rc[:3], np.arange(16) % 6-1].astype(np.int64)
    ra = np.where(ri % 3 == 0, (rc+1) % 5, -1)
    shifts = np.array([[0, 0], [2, 0], [0, 2], [-2, 0], [0, -2]], np.float32)
    core_rm = rootr + shifts[rc]
    aux_rm = rootr + shifts[np.maximum(ra, 0)]
    qm = rootq.copy()
    qm[qc >= 0] += shifts[qc[qc >= 0]]
    base = base_profile(rootq, rootr, qi, ri, qf, rf, truth)
    a = overlap_profile(base, qm, core_rm, aux_rm, qi, ri, qf, rf, truth, qc, rc, ra)
    b = overlap_profile(base, qm, core_rm, aux_rm, qi, ri, qf, rf, truth, qc, rc, ra, backend=full_rank)
    for key, value in a.items():
        if isinstance(value, np.ndarray) and not np.array_equal(value, b[key], equal_nan=value.dtype.kind == 'f'):
            raise AssertionError('Compact/full overlap profile differs: ' + key)
    if not np.array_equal(a['coverage'][qc < 0], np.ones((qc < 0).sum())):
        raise AssertionError('Root fallback must retain the full source target')
    # Independent candidate membership, physical frame and stable-ID top15 oracle.
    for row in range(len(qi)):
        view = qc[row]
        eligible = (ri != qi[row]) & (rf != qf[row])
        rm, q = rootr, rootq[row]
        if view >= 0:
            eligible &= (rc == view) | (ra == view)
            rm = core_rm.copy()
            rm[ra == view] = aux_rm[ra == view]
            q = qm[row]
        positions = np.flatnonzero(eligible)
        delta = rm[positions].astype(np.float64)-q.astype(np.float64)
        squared = delta[:, 0]*delta[:, 0]+delta[:, 1]*delta[:, 1]
        top = positions[np.lexsort((ri[positions], squared))[:15]]
        if not np.array_equal(a['map_top15_reference_ids'][row, :len(top)], ri[top]):
            raise AssertionError('Independent physical-frame top15 differs')
        if a['eligible_reference_count'][row] != len(positions):
            raise AssertionError('Independent overlap eligibility differs')
    return dict(passed=True, queries=19, references=128, full_fractional_profile_parity=True,
                independent_frame_top15=True, root_fallback=True, duplicate_ties=True, self_family_exclusion=True)


def run(spec, out):
    qualification = qualify()
    prepared = read(spec['preparation_result'])['result']
    source = read(checked(prepared['source']))['result']
    truth_record = read(checked(spec['truth_binding']))['result']
    truth = unbundle(truth_record['truth'])
    route = read(checked(spec['route_mechanism_binding']))['result']
    if prepared['scientific'] != spec['scientific'] or truth_record['source'] != prepared['source']:
        raise ValueError('Full source/registration identities differ')
    def array(b):
        return np.load(checked(b), allow_pickle=False)
    qi, ri = (array(source['roles'][role]['ids']).astype(np.int64) for role in ('query', 'reference'))
    qf, rf = (array(source['roles'][role]['families']).astype(np.int64) for role in ('query', 'reference'))
    qc = array(prepared['routes']['query']['core']).astype(np.int64)
    rc = array(prepared['routes']['reference']['core']).astype(np.int64)
    auxiliary = array(prepared['routes']['reference']['auxiliary_TON']).astype(np.int64)
    rootq, rootr = (array(prepared['normalized'][role]['root']) for role in ('query', 'reference'))
    if len(qi) != 4096 or len(ri) != 1000000 or len(np.intersect1d(qf, rf)) or len(np.intersect1d(qi, ri)):
        raise ValueError('Original clean4096/1M roles required; registered fractional budgets assume disjoint roles')
    started = time.monotonic()
    base = base_profile(rootq, rootr, qi, ri, qf, rf, truth)
    times = {'root-all': time.monotonic()-started}
    records = {}
    qs, rs = Rows(source['roles']['query']), Rows(source['roles']['reference'])
    try:
        names = ['root-all'] + [a+'-restricted-root' for a in ('B', 'T', 'O', 'N')]
        projection = None
        if spec.get('projection_result'):
            projection = read(spec['projection_result'])['result']
            if projection['pilot'] or projection['preparation'] != bind(spec['preparation_result']):
                raise ValueError('Production coordinates must match frozen preparation')
            names += [a+'-head' for a in ('B', 'T', 'O')]
        for name in names:
            begun = time.monotonic()
            arm = name.split('-')[0]
            if name == 'root-all':
                profile = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in base.items()}
            else:
                ra = np.full(len(ri), -1, np.int64) if arm == 'B' else auxiliary[:, ('T', 'O', 'N').index(arm)]
                qm, rm, am = rootq, rootr, None
                if name.endswith('-head'):
                    model_key = arm+'-u'+str(spec['successful_updates'])
                    qplaced = array(projection['coordinates'][model_key]['query'])
                    rplaced = array(projection['coordinates'][model_key]['reference'])
                    qm, rm = qplaced[:, 0], rplaced[:, 0]
                    am = None if arm == 'B' else rplaced[:, 1]
                def progress(view, queries):
                    write(out/'progress.json', dict(profile=name, last_view=view, view_queries=queries,
                          complete_profiles=list(records), elapsed_seconds=time.monotonic()-started))
                profile = overlap_profile(base, qm, rm, am, qi, ri, qf, rf, truth, qc, rc, ra, checkpoint=progress)
                expected = unbundle(route['arrays'])
                if not np.array_equal(profile['coverage'], expected[arm+'_coverage']):
                    raise AssertionError('Full profile/source route coverage differs: '+arm)
                if not np.array_equal(profile['eligible_reference_count'], expected[arm+'_eligible_reference_count']):
                    raise AssertionError('Full profile/source route payload differs: '+arm)
            inverse = inverse_mass_thresholds(profile, np.array([.25, .5, .75, .9, 1])*15)
            excess = source_excess(qs, rs, profile, truth)
            difference = excess.pop('map_top15_source_excess')
            normalized = np.full(len(qi), np.nan)
            positive = (excess['source_top15_mean_squared_distance'] > 0) & np.isfinite(difference)
            normalized[positive] = difference[positive]/excess['source_top15_mean_squared_distance'][positive]
            profile.update(**excess, map_top15_source_excess=normalized,
                map_top15_source_excess_unnormalized=difference, inverse_budgets=inverse['inverse_budgets'],
                inverse_target_masses=inverse['target_masses'], inverse_full_view_mass=inverse['full_view_recovered_mass'],
                zero_recovery=profile['recall'] == 0)
            folder = out/'retained'/name
            folder.mkdir(exist_ok=True)
            write(folder/'profile.json', bundle(folder/'profile.npz', profile))
            records[name] = dict(profile=bind(folder/'profile.json'), mean_coverage=float(profile['coverage'].mean()),
                mean_recall=profile['recall'].mean(0).tolist(), zero_coverage=int((profile['coverage'] == 0).sum()),
                zero_recovery=profile['zero_recovery'].sum(0).tolist(), mean_payload=float(profile['eligible_reference_count'].mean()))
            times[name] = times.get(name, 0.)+time.monotonic()-begun
            write(out/'progress.json', dict(complete_profiles=list(records), times=times))
            del profile
            gc.collect()
    finally:
        qs.close()
        rs.close()
    return dict(scientific=spec['scientific'], preparation=bind(spec['preparation_result']),
                source_truth=spec['truth_binding'], route_mechanism=spec['route_mechanism_binding'],
                profiles=records, times=times, qualification=qualification,
                host_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                scope='All4096/clean1M source targets, full fractional source/map ties and six registered half-up budgets. One default core or full root; spilled reference decoded in the query-selected view. Restricted roots are descriptive mandatory controls, not an admission veto. Cohort tails/paired uncertainty/serving remain separate consumers.')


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
