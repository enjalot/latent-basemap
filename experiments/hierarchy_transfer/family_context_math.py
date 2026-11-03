"""Fixed contrasts for a bounded reference-family context intervention."""
from pathlib import Path
import numpy as np
from common import H, read, sha

BUDGETS = [15, 250, 2000, 16000]
MAPS = ['small_whole250', 'large_flat263long', 'small_fine15_policy']
POPULATIONS = ['family', 'random']


def bound(root, filename):
    root = Path(root)
    r = read(root/'complete.json')
    assert sha(root/filename) == r['files'][filename]
    return np.load(root/filename)


def columns():
    columns = []
    for pop in POPULATIONS:
        for candidate in ['small_fine15_policy', 'large_flat263long']:
            columns.extend({'candidate': candidate, 'control': 'small_whole250', 'truth': pop, 'budget': b} for b in BUDGETS)
    for candidate in ['small_fine15_policy', 'large_flat263long']:
        columns.extend({'candidate': candidate, 'control': 'small_whole250', 'truth': 'family_minus_random_interaction', 'budget': b} for b in BUDGETS)
    for label in MAPS:
        columns.extend({'candidate': label, 'control': label, 'truth': 'family_minus_random_population', 'budget': b} for b in BUDGETS)
    assert len(columns) == 36
    return columns


def contrasts(scores):
    values = []
    for c in columns():
        b = BUDGETS.index(c['budget'])
        a, z = c['candidate'], c['control']
        if c['truth'] in POPULATIONS:
            pop = c['truth']
            values.append(scores[pop][a][:, b]-scores[pop][z][:, b])
        elif c['truth'] == 'family_minus_random_interaction':
            values.append((scores['family'][a][:, b]-scores['family'][z][:, b])
                          -(scores['random'][a][:, b]-scores['random'][z][:, b]))
        else:
            values.append(scores['family'][a][:, b]-scores['random'][a][:, b])
    return np.column_stack(values)


def bytes_guard():
    seen, total = set(), 0
    for root in H.glob('family-context-*'):
        if root.is_dir():
            for p in root.rglob('*'):
                if p.is_file():
                    s = p.stat()
                    key = (s.st_dev, s.st_ino)
                    if key not in seen:
                        total += s.st_blocks*512
                        seen.add(key)
    assert total < 4*2**30, 'familycontext4GiB combined artifact cap'
    return total


def fixture():
    rng = np.random.default_rng(202610182810)
    scores = {pop: {label: rng.uniform(size=(37, 4)) for label in MAPS} for pop in POPULATIONS}
    got = contrasts(scores)
    for q in range(37):
        for j, c in enumerate(columns()):
            b, a, z = BUDGETS.index(c['budget']), c['candidate'], c['control']
            if c['truth'] in POPULATIONS:
                expected = float(scores[c['truth']][a][q, b])-float(scores[c['truth']][z][q, b])
            elif c['truth'] == 'family_minus_random_interaction':
                expected = (float(scores['family'][a][q, b])-float(scores['random'][a][q, b]))-(float(scores['family'][z][q, b])-float(scores['random'][z][q, b]))
            else:
                expected = float(scores['family'][a][q, b])-float(scores['random'][a][q, b])
            assert abs(got[q, j]-expected) < 5e-16
    return {'status': 'passed', 'independent_scalar_contrasts': 37*36, 'interaction_alternative_algebra': True}


def component_scores(reference, query, ip, ids, mass, within, budgets=BUDGETS):
    """One geometric query, additive source-truth components, unchanged denominator."""
    from scipy.spatial import cKDTree
    from score_math import audit
    reference, query = np.asarray(reference, np.float64), np.asarray(query, np.float64)
    assert mass.shape == within.shape and np.all(within >= 0) and np.all(within <= mass)
    tree = cKDTree(reference)
    distance, _ = tree.query(query, k=budgets, workers=2)
    values = np.empty((len(query), len(budgets), 3), np.float64)
    components = [mass, within, mass-within]
    ties = []
    for j, b in enumerate(budgets):
        cut = distance[:, j]
        eps = 8*np.finfo(float).eps*np.maximum(1, cut)
        lo, hi = cut-eps, cut+eps
        inside = tree.query_ball_point(query, np.maximum(lo, 0), return_length=True, workers=2)
        inside[lo < 0] = 0
        total = tree.query_ball_point(query, hi, return_length=True, workers=2)
        tied = total-inside
        assert np.all(inside <= b) and np.all(total >= b) and np.all(tied > 0)
        credit = (b-inside)/tied
        for q in range(len(query)):
            a, z = ip[q:q+2]
            dist = np.linalg.norm(reference[ids[a:z]]-query[q], axis=1)
            selected = np.where(dist <= lo[q], 1., np.where(dist <= hi[q], credit[q], 0.))
            for k, weights in enumerate(components):
                values[q, j, k] = np.dot(weights[a:z], selected)/15
        ties.append({'budget': b, 'queries_with_ties': int(np.sum(tied > 1)), 'largest_tie': int(tied.max())})
    assert np.isfinite(values).all() and values.min() >= -1e-13 and values.max() <= 1+1e-13
    np.testing.assert_allclose(values[:, :, 0], values[:, :, 1]+values[:, :, 2], atol=1e-13, rtol=0)
    checks = [audit(reference, query, ip, ids, weights, values[:, :, k], count=min(8, len(query)), budgets=budgets)
              for k, weights in enumerate(components)]
    return values, {'ties': ties, 'component_full_distance_witnesses': checks, 'within_outside_additivity': True}


def component_view(refids, reference, qids, query, ip, ids, mass, within, nref):
    assert len(refids) == len(reference) == len(np.unique(refids)) and len(qids) == len(query) > 0
    inverse = np.full(nref, -1, np.int32)
    inverse[refids] = np.arange(len(refids))
    offsets, selected, weights, ownweights, coverage = [0], [], [], [], []
    for q in qids:
        a, z = ip[q:q+2]
        mapped = inverse[ids[a:z]]
        keep = mapped >= 0
        selected.append(mapped[keep])
        weights.append(mass[a:z][keep])
        ownweights.append(within[a:z][keep])
        offsets.append(offsets[-1]+int(keep.sum()))
        coverage.append(float(mass[a:z][keep].sum()/15))
    coverage = np.asarray(coverage)
    if len(refids) == 0:
        np.testing.assert_array_equal(coverage, np.zeros_like(coverage))
        return np.zeros((len(qids), 2, 3)), coverage, {'empty_view_all_truth_missed': True}
    values, check = component_scores(reference, query, np.asarray(offsets, np.int64),
        np.concatenate(selected), np.concatenate(weights), np.concatenate(ownweights),
        budgets=[min(15, len(refids)), min(250, len(refids))])
    assert np.all(values[:, :, 0] <= coverage[:, None]+1e-13)
    return values, coverage, check


def component_fixture():
    from score_math import map_recall
    rng = np.random.default_rng(202610182811)
    refs, query = rng.normal(size=(40, 3)), rng.normal(size=(5, 3))
    # Twenty tied source neighbors carry total mass15. Family components vary per query.
    ids = np.concatenate([rng.choice(40, 20, replace=False) for _ in range(5)]).astype(np.int32)
    ip, mass = np.arange(0, 101, 20, dtype=np.int64), np.full(100, .75)
    own = mass*(np.arange(100)%3 == 0)
    checks = []
    for all_tied in [False, True]:
        r, q = (np.zeros_like(refs), np.zeros_like(query)) if all_tied else (refs, query)
        values, audit = component_scores(r, q, ip, ids, mass, own, budgets=[3, 15, 40])
        old, _ = map_recall(r, q, ip, ids, mass, budgets=[3, 15, 40], workers=2)
        np.testing.assert_array_equal(values[:, :, 0], old)
        for count in [0, 3, 40]:
            selected = np.arange(count, dtype=np.int32)
            got, coverage, witness = component_view(selected, r[selected], np.arange(5), q, ip, ids, mass, own, 40)
            assert np.all(got[:, :, 0] <= coverage[:, None]+1e-13)
            if count == 40:
                expected, _ = component_scores(r, q, ip, ids, mass, own, budgets=[15, 40])
                np.testing.assert_array_equal(got, expected)
        checks.append({'all_coordinate_ties': all_tied, 'total_bitexact_to_original_scorer': True, 'global_witnesses': audit})
    return {'status': 'passed', 'source_and_map_ties': True, 'global_and_sparse_components': checks,
            'empty_tiny_complete_views': True, 'unchanged_global_denominator15': True}
