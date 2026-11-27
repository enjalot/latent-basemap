"""Original M2 R3 route-only mechanism readout, never a veto on fitted controls."""
from pathlib import Path
import math
import sys
import time
import traceback
import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle
from .m2_spill_geometry_v1 import scores
from experiments.benchmark_20261019.truth import array_sha256


@njit(cache=False, fastmath=False, parallel=False)
def radius_crowding(qh, rh, qrow, rpos, rawq, rawr, coreq, books, norms, active, enabled, tau):
    radii = np.empty(len(rpos), np.float64)
    crowding = np.full(len(rpos), -1, np.int16)
    proxy = np.zeros(len(rpos), np.bool_)
    for at in range(len(rpos)):
        q, r = qrow[at], rpos[at]
        total = 0.
        for j in range(16):
            delta = np.float64(qh[q, j]) - np.float64(rh[r, j])
            square = delta * delta
            total = total + square
        radius = math.sqrt(total)
        radii[at] = radius
        if coreq[q] < 0:
            continue
        if rawq[q] == rawr[r]:
            proxy[at] = True
        elif enabled and radius <= tau:
            values = scores(rh[r], books, norms, rawr[r])
            n = 0
            for p in range(256):
                if active[p] and p != rawr[r] and values[0, p] <= radius:
                    n += 1
            crowding[at] = n
            proxy[at] = n <= 1
    return radii, crowding, proxy


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    guard = threadpool_limits(1)
    try:
        prep = read(spec['preparation_result'])['result']
        source = read(checked(prep['source']))['result']
        truth_record = read(checked(spec['truth_binding']))['result']
        if truth_record['source'] != prep['source']:
            raise ValueError('Exact original truth/source identity required')
        truth = unbundle(truth_record['truth'])
        def array(b): return np.load(checked(b), allow_pickle=False)
        qi, ri = (array(source['roles'][role]['ids']).astype(np.int64) for role in ('query', 'reference'))
        qf, rf = (array(source['roles'][role]['families']).astype(np.int64) for role in ('query', 'reference'))
        for key, values in [('query_ids_sha256', qi), ('reference_ids_ordered_sha256', ri),
                            ('query_families_sha256', qf), ('reference_families_sha256', rf)]:
            if array_sha256(values) != truth[key]: raise ValueError('Truth roster mismatch: ' + key)
        if len(qi) != 4096 or len(ri) != 1000000 or len(np.unique(qf)) != 4096:
            raise ValueError('Original one-query-per-family clean panel required')
        if len(np.intersect1d(qf, rf)) or len(np.intersect1d(qi, ri)):
            raise ValueError('Clean-role source exclusions must be empty')
        order = np.argsort(ri, kind='stable')
        lookup = np.searchsorted(ri[order], truth['ids'])
        if np.any(lookup >= len(ri)) or not np.array_equal(ri[order[lookup]], truth['ids']):
            raise ValueError('Source target absent from same reference population')
        pos = order[lookup]
        offsets, weights = truth['offsets'], truth['weights']
        query_row = np.repeat(np.arange(len(qi)), np.diff(offsets))
        qc = array(prep['routes']['query']['core'])
        rc = array(prep['routes']['reference']['core'])
        qa = array(prep['routes']['query']['auxiliary_TON'])
        ra = array(prep['routes']['reference']['auxiliary_TON'])
        records, eligibility = {}, {}
        arrays = dict(query_ids=qi, query_families=qf, default_view=qc,
                      truth_reference_positions=pos, truth_offsets=offsets, truth_weights=weights,
                      query_auxiliary_TON=qa)
        for arm, col in [('B', None), ('T', 0), ('O', 1), ('N', 2)]:
            eligible = (qc[query_row] < 0) | (qc[query_row] == rc[pos])
            members = rc[rc >= 0]
            if col is not None:
                eligible |= (qc[query_row] >= 0) & (qc[query_row] == ra[pos, col])
                members = np.r_[members, ra[ra[:, col] >= 0, col]]
            counts = np.bincount(members, minlength=256)
            coverage = np.add.reduceat(weights * eligible, offsets[:-1]) / 15
            payload = np.full(len(qi), len(ri), np.int64)
            payload[qc >= 0] = counts[qc[qc >= 0]]
            eligibility[arm] = eligible
            arrays[arm + '_coverage'] = coverage
            arrays[arm + '_eligible_reference_count'] = payload
            arrays[arm + '_truth_eligible'] = eligible
            records[arm] = dict(mean_coverage=float(coverage.mean()), mean_excluded_mass=float((1 - coverage).mean()),
                zero_coverage_queries=int((coverage == 0).sum()), root_fallback_queries=int((qc < 0).sum()),
                selected_payload=dict(mean=float(payload.mean()), maximum=int(payload.max()),
                    quantiles={str(p): float(np.quantile(payload, p, method='linear')) for p in (.5, .9, .95, .99)}),
                reference_membership_incidences=len(members), per_view_population=counts.tolist())
            if arm != 'B' and np.any(coverage < arrays['B_coverage']):
                raise AssertionError('Spill lost an original core source target')
        activated_ref = array(prep['routes']['reference']['activated'])
        excluded = ~eligibility['B']
        total_excluded_mass = float(weights[excluded].sum())
        activated_excluded_mass = float(weights[excluded & activated_ref[pos]].sum())
        opportunity = None if total_excluded_mass == 0 else activated_excluded_mass / total_excluded_mass
        radii, crowding, proxy = radius_crowding(
            array(prep['normalized']['query']['h']), array(prep['normalized']['reference']['h']),
            query_row, pos, array(prep['routes']['query']['raw_owner']),
            array(prep['routes']['reference']['raw_owner']), qc, array(prep['books']),
            array(prep['center_norms']), array(prep['active']), prep['threshold']['enabled'],
            prep['threshold']['tau'] or 0.)
        arrays.update(source_pair_h_radius=radii, source_pair_crowding=crowding,
                      source_pair_numerical_proxy=proxy)
        active_pairs = qc[query_row] >= 0
        proxy_mass = np.add.reduceat(weights * proxy, offsets[:-1]) / 15
        proxy_mass[qc < 0] = np.nan
        arrays['numerical_proxy_mass_fraction'] = proxy_mass
        write(out / 'retained/routing.json', bundle(out / 'retained/routing.npz', arrays))
        write(out / 'result.json', dict(status='complete', result=dict(scientific=spec['scientific'],
            preparation=bind(spec['preparation_result']), source_truth=spec['truth_binding'],
            arrays=bind(out / 'retained/routing.json'), routes=records,
            activated_excluded_opportunity=dict(original_excluded_source_mass=total_excluded_mass,
                activated_excluded_source_mass=activated_excluded_mass, fraction=opportunity,
                fixed_descriptive_threshold=.25, not_an_admission_veto=True),
            numerical_radius_crowding_proxy=dict(active_query_count=int((qc >= 0).sum()),
                mean_mass_fraction_active_queries=float(np.nanmean(proxy_mass)),
                proxy_items_excluded_by_actual_T=int((proxy & active_pairs & ~eligibility['T']).sum()),
                proxy_excluded_source_mass=float(weights[proxy & active_pairs & ~eligibility['T']].sum()),
                scope='Finite floating-point radius/crowding proxy plus actual membership; not a uniform real-arithmetic certificate or decoder-quality guarantee.'),
            scope='Original pre-fit route-only diagnostic on all4096/1M. Point estimates only; pairedfamily uncertainty follows the complete registered comparison. No fitted-head outcome, gate change, arm omission, threshold tuning or budget-based scientific rejection.'),
            elapsed_seconds=time.monotonic() - start))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic() - start))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
