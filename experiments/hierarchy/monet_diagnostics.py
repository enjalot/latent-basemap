"""Decompose full-density hierarchy failures without opening confirmation."""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked
from monet_scores import check, bind_geometry, ROLES, REGIONS, PARENTS, GRAPHS, FITS, S, BUDGETS

OUT = H / 'monet-hierarchy-diagnostics-v1'
SCORES = H / 'monet-hierarchy-scores-v1'


def training_recall(reference, sample, source):
    result = np.empty((len(sample), 3), np.float64)
    for i, row in enumerate(sample):
        check(); distances = np.linalg.norm(reference-reference[row], axis=1); distances[row] = np.inf
        truth_distance = distances[source[row]]
        for bi, budget in enumerate(BUDGETS):
            boundary = np.partition(distances, budget-1)[budget-1]
            tol = 8*np.finfo(np.float64).eps*max(1, boundary)
            strict = int((distances <= boundary-tol).sum())
            inclusive = int((distances <= boundary+tol).sum())
            assert strict <= budget <= inclusive and inclusive > strict
            result[i, bi] = np.where(truth_distance <= boundary-tol, 1.,
                np.where(truth_distance <= boundary+tol, (budget-strict)/(inclusive-strict), 0.)).mean()
    return result


def region(d, w):
    key = f'{d}d-w{w:02d}'; dest = OUT / key; dest.mkdir(); check()
    geometry, audit = bind_geometry(d, w)
    role = read(ROLES / key / 'roles.json')
    for name, digest in role['files'].items(): checked(ROLES / key / name, digest)
    idx = np.load(ROLES / key / 'reference-fullpos.u32.npy')
    mm = np.load(S / ('monet-clip-fullcorpus-proj-4m-20260905' if d == 2 else 'monet-clip-fullcorpus-proj-4m-3d-20260905') / 'coords.f32.npy', mmap_mode='r')
    native = mm[idx].astype(np.float64); del mm
    geometry = {'native': native, **geometry}
    graph = REGIONS / key; record = read(graph / 'complete.json')
    for name, digest in record['files'].items(): checked(graph / name, digest)
    source = np.load(graph / 'neighbors-with-self.i32.npy')[:, 1:16]
    np.testing.assert_array_equal(np.load(graph / 'neighbors-with-self.i32.npy')[:, 0], np.arange(len(idx)))
    assert np.all(source != np.arange(len(idx))[:, None])
    sample = np.sort(np.random.default_rng(2026101895+d*100+w).choice(len(idx), 128, replace=False))
    np.save(dest / 'training-witness.u32.npy', sample.astype(np.uint32))
    train = {}
    for name, coords in geometry.items():
        values = training_recall(coords, sample, source); np.save(dest / f'{name}-training-recall.f64.npy', values)
        train[name] = values.mean(0).tolist()
    child_root = GRAPHS / key; owner = np.load(child_root / 'owner.i8.npy'); centers = np.load(child_root / 'centers.f64.npy')
    membership = np.zeros((len(idx), 4), bool); radii = np.empty(4)
    for j in range(4):
        sub = np.load(child_root / f'child{j}/parent-indices.u32.npy'); membership[sub, j] = True
        radii[j] = np.linalg.norm(geometry['parent100'][sub]-centers[j], axis=1).max()
    owned = owner >= 0
    retained = membership[source[owned], owner[owned, None]].mean(1)
    qrecord = read(SCORES / key / 'parent100/complete.json')
    canonical = np.load(SCORES / key / 'parent100/queries-conditional.f32.npy')
    parent_queries = canonical/qrecord['canonical_scale']+np.asarray(qrecord['canonical_center'])
    dist = np.linalg.norm(parent_queries[:, None]-centers, axis=2)
    routes = np.argsort(dist, axis=1, kind='stable'); np.save(dest / 'parent-query-routes.i8.npy', routes.astype(np.int8))
    offset = np.load(graph / 'truth-indptr.u32.npy'); truth = np.load(graph / 'truth-indices.u32.npy'); mass = np.load(graph / 'truth-weights.f64.npy')
    route = {}
    for count in [1, 2, 4]:
        coverage = np.empty(128); candidates = np.empty(128, np.int32)
        for q in range(128):
            take = membership[:, routes[q, :count]].any(1)
            candidates[q] = take.sum(); lo, hi = offset[q:q+2]
            coverage[q] = mass[lo:hi][take[truth[lo:hi]]].sum()/15
        np.save(dest / f'route{count}-source-coverage.f64.npy', coverage)
        np.save(dest / f'route{count}-reference-count.i32.npy', candidates)
        route[str(count)] = {'mean_source15_coverage': float(coverage.mean()),
                            'source15_coverage_quantiles': np.quantile(coverage, [0,.1,.5,.9,1]).tolist(),
                            'mean_reference_count': float(candidates.mean())}
    # Cohorts are the frozen native-window inner/outer query strata; they are
    # not recomputed from candidate coordinates or quality.
    means = {}
    masks = {'inner': np.arange(128) < 64, 'outer': np.arange(128) >= 64}
    seam = np.sort(dist, axis=1)[:, 0]/np.sort(dist, axis=1)[:, 1] > .8
    masks.update(parent_child_seam=seam, parent_child_interior=~seam)
    for name in geometry:
        sub = SCORES / key / name; receipt = read(sub / 'complete.json')
        for f in ['affine-recall.f64.npy', 'conditional-recall.f64.npy']: checked(sub / f, receipt['files'][f])
        values = np.load(sub / 'conditional-recall.f64.npy')
        means[name] = {label: {'n': int(mask.sum()), 'recall': values[mask].mean(0).tolist() if mask.any() else None}
                       for label, mask in masks.items()}
    # Verify the saved role ordering before interpreting the first64 as inner.
    raw = np.load(H / f'monet-scale-geometry/clip4m-{d}d/full103m-nearest50k.u32.npy', mmap_mode='r')[w]
    ranks = {int(value): i for i, value in enumerate(raw)}
    qids = np.load(ROLES / key / 'development-fullpos.u32.npy')
    assert all(ranks[int(v)] < 25000 for v in qids[:64]) and all(ranks[int(v)] >= 25000 for v in qids[64:])
    result = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w,
              'training_stored_top15_means': train, 'unseen_conditional_cohorts': means,
              'training_owned_fraction': float(owned.mean()),
              'training_owned_source15_coverage_mean': float(retained.mean()),
              'parent_routed_source15_coverage': route,
              'queries_outside_all_child_radii': int((~(dist <= radii).any(1)).sum()),
              'parent_child_seam_queries': int(seam.sum()), 'geometry_audit': audit,
              'files': {p.name: sha(p) for p in dest.glob('*.npy')},
              'confirmation_quality_opened': False}
    write(dest / 'complete.json', result)
    return result


def run():
    start = time.monotonic(); plan = read(H / 'monet-hierarchy-diagnostics-intent-v1.json')
    write(OUT / 'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    records = []
    for d in [2, 3]:
        for w in range(16):
            records.append(region(d, w))
            write(OUT / 'progress.json', {'status': 'decomposing_fit_transfer_routing', 'utc': now(), 'completed': len(records), 'total': 32})
    dimensions = {}
    for d in [2, 3]:
        rows = [r for r in records if r['dimension'] == d]
        dimensions[str(d)] = {'training_stored_top15_means': {name: np.mean([r['training_stored_top15_means'][name] for r in rows], axis=0).tolist()
                           for name in ['native','parent100','flat200','restart100','hierarchy']},
              'owned_fraction': float(np.mean([r['training_owned_fraction'] for r in rows])),
              'owned_source15_coverage': float(np.mean([r['training_owned_source15_coverage_mean'] for r in rows])),
              'query_source15_route_coverage': {str(n): float(np.mean([r['parent_routed_source15_coverage'][str(n)]['mean_source15_coverage'] for r in rows])) for n in [1,2,4]}}
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'dimensions': dimensions, 'regions': records, 'confirmation_quality_opened': False,
          'scope': 'Post-result diagnostics, no new candidate selection family. Training membership uses stored exact top15 identities without expanding source boundary ties; map ties are fractional and self is excluded. Unseen route coverage uses qualified complete-boundary truth. No heldout claim from fitted training witnesses.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
