"""Complete M2 accepted-exposure counts from saved counters; no event replay."""
from pathlib import Path
import sys, time, traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_m1_cohorts_v1 import array
from .owner_r4_truth_v1 import bundle
from .owner_p1_profiles_v1 import unbundle


def family_counts(prefix, family, mask, nodes):
    pairs = np.empty(int(mask.sum()), dtype=[('prefix', '<i8'), ('family', '<i8')])
    pairs['prefix'] = prefix[mask]
    pairs['family'] = family[mask]
    pairs = np.unique(pairs)
    return np.bincount(pairs['prefix'], minlength=nodes), int(np.unique(family[mask]).size)


def main(path):
    import torch
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    guard = threadpool_limits(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        source = read(spec['source_result'])['result']
        books = read(spec['books_result'])['result']
        fit = read(spec['fit_result'])['result']
        prior = read(spec['diagnostics_result'])['result']
        state = torch.load(checked(fit['latest']), map_location='cpu', weights_only=False)
        if state['updates'] != 65536 or state['scientific'] != spec['scientific']:
            raise ValueError('Requires the unchanged complete M2 fit')
        paths = array(books['routes']['RQ']['train']['paths'])
        active = array(books['registries']['RQ']['active'])
        families = array(source['roles']['train']['families'])
        a = array(source['graph']['a'])
        b = array(source['graph']['b'])
        results = {}
        # This fixture checks shared-family counting across multiple prefixes.
        pc, total = family_counts(np.array([0, 0, 1, 1]), np.array([7, 7, 7, 8]),
                                  np.ones(4, bool), 2)
        if pc.tolist() != [1, 2] or total != 2:
            raise AssertionError('Distinct-family counting fixture')
        for l in range(3):
            prefix = paths[:, l]
            seen_edge = np.asarray(state['edge_seen'][l], dtype=bool)
            seen = np.asarray(state['vertex_counts'][l]) > 0
            eligible = (prefix[a] == prefix[b]) & active[prefix[a]]
            if np.any(seen_edge & ~eligible):
                raise AssertionError('Actual edge outside the registered active prefix')
            endpoints = np.zeros(len(families), bool)
            endpoints[a[eligible]] = True
            endpoints[b[eligible]] = True
            from_edges = np.zeros(len(families), bool)
            from_edges[a[seen_edge]] = True
            from_edges[b[seen_edge]] = True
            if not np.array_equal(from_edges, seen):
                raise AssertionError('Accepted edge and endpoint counters disagree')
            distinct_edges = np.bincount(prefix[a[seen_edge]], minlength=len(active))
            seen_families, total_seen = family_counts(prefix, families, seen, len(active))
            eligible_families, total_eligible = family_counts(prefix, families, endpoints, len(active))
            member_families, total_members = family_counts(prefix, families, active[prefix], len(active))
            prior_arrays = unbundle(read(checked(prior['training_exposure'][str(l + 1)]['pernode'])))
            eligible_n = prior_arrays['positive_eligible']
            seen_n = prior_arrays['seen_positive_eligible']
            populated = active & (eligible_n > 0)
            fractions = seen_n[populated].astype(np.float64) / eligible_n[populated]
            family_fractions = seen_families[populated].astype(np.float64) / eligible_families[populated]
            if int(distinct_edges.sum()) != prior['training_exposure'][str(l + 1)]['distinct_original_edges_seen']:
                raise AssertionError('Distinct-edge total mismatch')
            f = out / 'retained' / f'L{l + 1}'
            f.mkdir()
            write(f / 'arrays.json', bundle(f / 'arrays.npz', dict(
                active=active, populated=populated, distinct_edges_seen=distinct_edges,
                distinct_families_seen=seen_families, distinct_families_positive_eligible=eligible_families,
                distinct_families_active_members=member_families, eligible_endpoints=eligible_n,
                exposed_endpoints=seen_n, positive_occurrences=prior_arrays['prefix_positive_occurrences'])))
            results[str(l + 1)] = dict(
                distinct_edges_seen=int(seen_edge.sum()), distinct_families_seen=total_seen,
                distinct_families_positive_eligible=total_eligible, distinct_families_active_members=total_members,
                active_prefixes_with_eligible_endpoints=int(populated.sum()),
                endpoint_fraction_quantiles=np.quantile(fractions, [0, .01, .05, .5, .95, .99, 1], method='inverted_cdf').tolist(),
                family_fraction_quantiles=np.quantile(family_fractions, [0, .01, .05, .5, .95, .99, 1], method='inverted_cdf').tolist(),
                quantile_probabilities=[0, .01, .05, .5, .95, .99, 1],
                prefixes_below_90_percent_endpoint_exposure=np.flatnonzero(populated)[fractions < .9].tolist(),
                arrays=bind(f / 'arrays.json'))
        write(out / 'result.json', dict(status='complete', result=dict(
            levels=results, scientific=spec['scientific'], fit=bind(spec['fit_result']),
            prior=bind(spec['diagnostics_result']),
            scope='Actual accepted positive exposures at all 65536 committed updates, common to A/C/U. Distinct families are deduplicated within each prefix and independently over each whole level; prefix counts need not sum to the level union. Per-prefix tails are descriptive, not replacement gates. All clean development query/reference families remain unseen by this training role.'),
            elapsed_seconds=time.monotonic() - start))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
                                       scientific_rejection=False, elapsed_seconds=time.monotonic() - start))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
