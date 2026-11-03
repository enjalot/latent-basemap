"""M2 R3 CPU membership/event preparation while independent GPU fits run."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_r4_assets_v1 import save_array
from .m2_spill_geometry_v1 import center_norms, primary, auxiliaries, threshold, expanded_edges, postings


def array(binding):
    return np.load(checked(binding), allow_pickle=False)


def stats(values):
    values = np.asarray(values, np.float64)
    finite = values[np.isfinite(values)]
    return dict(rows=len(values), finite=len(finite), nan=int(np.isnan(values).sum()),
                positive_infinity=int(np.isposinf(values).sum()),
                minimum=float(finite.min()) if len(finite) else None,
                maximum=float(finite.max()) if len(finite) else None,
                mean=float(finite.mean()) if len(finite) else None,
                quantiles={str(p): float(np.quantile(finite, p, method='higher'))
                           for p in (.01, .1, .25, .5, .75, .9, .95, .99)} if len(finite) else None)


def run(spec, out):
    source = read(checked(spec['source_binding']))['result']
    old = read(checked(spec['books_binding']))['result']
    if old['source'] != spec['source_binding']:
        raise ValueError('Reused normalization/books must bind the identical source')
    books = array(old['books']['RQ'])[:2].copy()
    if books.shape != (2, 16, 16) or books.dtype != np.float32 or not np.isfinite(books).all():
        raise ValueError('Exact two FP32 RQ books required')
    if not np.array_equal(books[:, 0].view(np.uint32), np.zeros((2, 16), np.uint32)):
        raise ValueError('Reserved centers must be positive zero')
    t = time.monotonic()
    norms = center_norms(books)
    compile_and_norm_seconds = time.monotonic() - t
    ids = array(source['roles']['train']['ids'])
    families = array(source['roles']['train']['families'])
    a, b, weight = (array(source['graph'][k]) for k in ('a', 'b', 'weight'))
    if len(ids) != 1000000 or not np.all(ids[1:] > ids[:-1]):
        raise ValueError('Original ID-sorted complete A1M required')
    if not np.all(a < b) or not np.isfinite(weight).all() or not np.all(weight > 0):
        raise ValueError('Invalid inherited undirected graph')
    rows = array(old['registries']['RQ']['rows'])[17:273]
    nfamilies = array(old['registries']['RQ']['families'])[17:273]
    edges = array(old['registries']['RQ']['edges'])[17:273]
    active = (rows >= 128) & (nfamilies >= 16) & (edges >= 64)
    if not np.array_equal(active, array(old['registries']['RQ']['active'])[17:273]):
        raise ValueError('Raw level2 support differs from inherited ancestor-gated registry')
    routes, role_timings, raw_arrays = {}, {}, {}
    cutoff = None
    for role in ('train', 'calibration', 'query', 'reference'):
        t = time.monotonic()
        h = array(old['normalized'][role]['h'])
        owner, gamma = primary(h, books, norms)
        inherited_codes = array(old['routes']['RQ'][role]['codes'])
        inherited_owner = 16 * inherited_codes[:, 0].astype(np.int16) + inherited_codes[:, 1]
        inherited_gamma = array(old['routes']['RQ'][role]['margins'])[:, :2].min(1)
        if not np.array_equal(owner, inherited_owner) or not np.array_equal(gamma, inherited_gamma):
            raise ValueError('Two-stage scalar primary route/margin differs: ' + role)
        if role == 'train':
            if not np.array_equal(np.bincount(owner, minlength=256), rows):
                raise ValueError('Core population identity mismatch')
            same = owner[a] == owner[b]
            if not np.array_equal(np.bincount(owner[a[same]], minlength=256), edges):
                raise ValueError('Core edge identity mismatch')
            unique = np.unique(owner.astype(np.uint64) * np.uint64(2**32) + families.astype(np.uint64))
            observed_families = np.bincount((unique // np.uint64(2**32)).astype(np.int64), minlength=256)
            if not np.array_equal(observed_families, nfamilies):
                raise ValueError('Core family identity mismatch')
            cutoff = threshold(gamma)
        primary_seconds = time.monotonic() - t
        t = time.monotonic()
        aux, score, gaps = auxiliaries(h, books, norms, owner, gamma, active,
                                     cutoff['enabled'], cutoff['tau'] or 0.)
        auxiliary_seconds = time.monotonic() - t
        core = np.where(active[owner], owner, -1).astype(np.int16)
        activated = (gamma <= cutoff['tau']) if cutoff['enabled'] else np.zeros(len(h), bool)
        available = (int(active.sum()) - active[owner].astype(np.int64)) > 0
        expected = activated & available
        if not np.array_equal(aux >= 0, np.repeat(expected[:, None], 3, axis=1)):
            raise ValueError('Auxiliary incidence law differs')
        if np.any((aux >= 0) & (aux == owner[:, None])) or not np.all(active[aux[aux >= 0]]):
            raise ValueError('Invalid auxiliary registry member')
        prefix = out / 'retained' / role
        prefix.mkdir()
        arrays = dict(raw_owner=owner, core=core, gamma=gamma, activated=activated,
                      auxiliary_TON=aux, chosen_score_TON=score, runner_gap_TON=gaps)
        routes[role] = {key: save_array(prefix / (key + '.npy'), value) for key, value in arrays.items()}
        role_timings[role] = dict(rows=len(h), primary_seconds=primary_seconds,
            auxiliary_seconds=auxiliary_seconds, activated_rows=int(activated.sum()),
            auxiliary_rows=int(expected.sum()), inactive_default_root_rows=int((core < 0).sum()),
            distinct_T_O_assignments=int((aux[:, 0] != aux[:, 1]).sum()),
            gamma=stats(gamma), scores={k: stats(score[:, i]) for i, k in enumerate(('T', 'O', 'N'))},
            runner_gaps={k: stats(gaps[:, i]) for i, k in enumerate(('T', 'O', 'N'))},
            exact_primary_margin_parity=True)
        raw_arrays[role] = arrays
        write(out / 'progress.json', dict(completed_roles=list(routes), last=role_timings[role]))
    rho = array(old['rho'])[17:273].copy()
    if not np.isfinite(rho).all() or not np.all(rho > 0):
        raise ValueError('Invalid frozen common core movement scales')
    tables = {}
    train = raw_arrays['train']
    for arm, column in [('B', None), ('T', 0), ('O', 1)]:
        t = time.monotonic()
        membership = np.column_stack((train['core'], np.full(len(ids), -1, np.int16)
                          if column is None else train['auxiliary_TON'][:, column]))
        edge_index, view, cdf = expanded_edges(a, b, weight, membership)
        if not len(cdf) or not np.isfinite(cdf).all() or cdf[-1] <= 0 or not np.all(np.diff(cdf) >= 0):
            raise ValueError('Positive finite expanding event CDF required')
        if arm == 'B':
            original = old['eligible']['2']
            if not np.array_equal(edge_index, array(original['edges'])):
                raise ValueError('Core-only eligible edge identity differs from rho producer')
            if not np.array_equal(view, array(original['prefix']) - 17):
                raise ValueError('Core-only view identity differs from rho producer')
            if not np.array_equal(cdf, array(original['cdf'])):
                raise ValueError('Core-only weights/CDF differ from rho producer')
        posted, offsets, inverse = postings(membership)
        unique_edges = np.unique(edge_index)
        endpoints = np.unique(np.r_[a[unique_edges], b[unique_edges]])
        prefix = out / 'retained' / arm
        prefix.mkdir()
        arrays = dict(membership=membership, edge_index=edge_index, view=view, cdf=cdf,
                      postings=posted, offsets=offsets, inverse=inverse,
                      eligible_unique_edges=unique_edges, eligible_endpoints=endpoints)
        tables[arm] = dict(arrays={key: save_array(prefix / (key + '.npy'), value)
                                  for key, value in arrays.items()},
            statistics=dict(expanded_edge_view_occurrences=len(edge_index),
                unique_eligible_edges=len(unique_edges), eligible_endpoints=len(endpoints),
                eligible_families=len(np.unique(families[endpoints])),
                original_undirected_edges=len(a), excluded_unique_edges=len(a) - len(unique_edges),
                cdf_total=float(cdf[-1]), rounded_zero_cdf_increments=int((np.diff(np.r_[0., cdf]) == 0).sum()), unique_eligible_weight=float(weight[unique_edges].astype(np.float64).sum()),
                expanded_postings=len(posted), core_rows=int((train['core'] >= 0).sum()),
                view_population=stats(np.diff(offsets)[active]),
                per_view_population=np.diff(offsets).tolist(), seconds=time.monotonic() - t))
        write(out / 'progress.json', dict(completed_roles=list(routes), completed_tables=list(tables)))
    training_payload = {}
    for arm, column in [('B', None), ('T', 0), ('O', 1), ('N', 2)]:
        if arm in tables:
            counts = np.asarray(tables[arm]['statistics']['per_view_population'])
        else:
            both = np.column_stack((train['core'], train['auxiliary_TON'][:, column]))
            counts = np.bincount(both[both >= 0], minlength=256)
        loads = np.ones(len(ids), np.float64)
        core_valid = train['core'] >= 0
        loads[core_valid] = counts[train['core'][core_valid]] / len(ids)
        training_payload[arm] = dict(per_view_population=counts.tolist(),
                                     selected_load_fraction=stats(loads))
    reference_root = array(old['normalized']['reference']['root']).astype(np.float64)
    centroid = reference_root.mean(0)
    raw_root_radius = float(np.sqrt(np.mean(np.sum((reference_root - centroid) ** 2, axis=1))))
    frozen_cohorts = dict(gamma_training_quantiles=stats(train['gamma'])['quantiles'],
        rare_active_view_core_count=float(np.quantile(rows[active], .1, method='higher')),
        gamma_near_tie_absolute=1e-6, auxiliary_relative_near_tie=1e-12,
        training_payload=training_payload,
        high_auxiliary_score_cutoffs={k: role_timings['train']['scores'][k]['quantiles']
                                     for k in ('T', 'O', 'N')},
        source_cohorts='Same source-support/family-only original M2R2 cohort identities; no inherited depth/active-ancestor/H0 labels.',
        timing='All train-only cutoffs frozen before any R3 head pilot or fit.')
    return dict(scientific=spec['scientific'], source=spec['source_binding'],
        reused_books_result=spec['books_binding'], normalized=old['normalized'], statistics=old['statistics'],
        books=save_array(out / 'retained/books.npy', books),
        center_norms=save_array(out / 'retained/center-norms.npy', norms),
        active=save_array(out / 'retained/active.npy', active),
        rho=save_array(out / 'retained/rho.npy', rho),
        core_registry={k: save_array(out / 'retained' / ('core-' + k + '.npy'), v)
                       for k, v in [('rows', rows), ('edges', edges), ('families', nfamilies)]},
        threshold=cutoff, routes=routes, tables=tables, frozen_cohorts=frozen_cohorts,
        root_radius=dict(rows=len(reference_root), centroid=centroid.tolist(), raw_radius=raw_root_radius,
                         radius=max(raw_root_radius, 1e-6), population=old['normalized']['reference']['root'],
                         definition='Fixed fullclean1M FP64 two-pass centroid then RMS Euclidean radius; no arrival recalibration.'),
        costs=dict(compile_and_norm_seconds=compile_and_norm_seconds, roles=role_timings),
        exact_parent_primary_route_reuse=True, exact_common_core_rho_reuse=True,
        navigation='All active two-token prefixes have root as sole parent; inactive default remains root even with an auxiliary.',
        scope='Fixed training-only overlap, tables and cohort cutoffs. R3 B/T/O heads not yet fit. Complete4096/1M original exposed roles; no new source graph, tuning on reference density, confirmation or protected data.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    start = time.monotonic()
    guard = threadpool_limits(1)
    try:
        result = run(spec, out)
        write(out / 'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic() - start))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic() - start))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
