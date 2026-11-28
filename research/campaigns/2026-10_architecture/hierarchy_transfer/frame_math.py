"""Rigid translations restrict seam correction without changing within-core geometry."""
import numpy as np
from scipy import sparse


def source_frames(parent, stitched, owner, laplacian):
    n = len(owner)
    m = int(owner.max())+1
    basis = sparse.csr_matrix((np.ones(n), (np.arange(n), owner)), shape=(n, m))
    counts = np.bincount(owner, minlength=m).astype(float)
    residual = stitched-parent
    small = (basis.T @ laplacian @ basis).toarray()
    rhs = -basis.T @ (laplacian @ residual)
    system = np.diag(counts)+small
    shift = np.linalg.solve(system, rhs)
    corrected = residual+shift[owner]
    before = float(np.sum(residual*(laplacian @ residual)))
    after = float(np.sum(counts[:, None]*shift**2)+np.sum(corrected*(laplacian @ corrected)))
    assert after <= before+1e-9*max(1, before)
    error = float(np.linalg.norm(system @ shift-rhs)/max(np.linalg.norm(rhs), 1e-20))
    assert error < 1e-12
    return stitched+shift[owner], shift, {'objective_before': before, 'objective_after': after,
                                        'normal_equation_relative_error': error}


def overlap_terms(ids, aligned, n, target_mass):
    multiplicity = np.bincount(np.concatenate(ids), minlength=n)
    assert np.all(multiplicity > 0)
    terms = []
    total = 0.
    for w in range(len(ids)):
        for v in range(w+1, len(ids)):
            shared, a, b = np.intersect1d(ids[w], ids[v], assume_unique=True, return_indices=True)
            weight = 1/multiplicity[shared]
            difference = aligned[w][a]-aligned[v][b]
            total += float(weight.sum())
            terms.append((w, v, difference, weight))
    assert total > 0 and target_mass > 0
    scale = target_mass/total
    return [(w, v, d, weight*scale) for w, v, d, weight in terms], {
        'shared_observation_pairs': sum(len(x[3]) for x in terms),
        'raw_pair_weight_sum': total, 'scaled_pair_weight_sum': target_mass, 'scale': scale,
        'multiplicity_quantiles': np.quantile(multiplicity, [0, .5, .9, 1]).tolist()}


def overlap_frames(stitched, owner, terms):
    m = int(owner.max())+1
    counts = np.bincount(owner, minlength=m).astype(float)
    system = np.diag(counts)
    rhs = np.zeros((m, stitched.shape[1]))
    before = 0.
    for w, v, difference, weight in terms:
        mass = float(weight.sum())
        system[w, w] += mass
        system[v, v] += mass
        system[w, v] -= mass
        system[v, w] -= mass
        force = np.sum(weight[:, None]*difference, axis=0)
        rhs[w] -= force
        rhs[v] += force
        before += float(np.sum(weight[:, None]*difference**2))
    shift = np.linalg.solve(system, rhs)
    after = float(np.sum(counts[:, None]*shift**2))
    for w, v, difference, weight in terms:
        after += float(np.sum(weight[:, None]*(difference+shift[w]-shift[v])**2))
    assert after <= before+1e-9*max(1, before)
    error = float(np.linalg.norm(system @ shift-rhs)/max(np.linalg.norm(rhs), 1e-20))
    assert error < 1e-12
    return stitched+shift[owner], shift, {'objective_before': before, 'objective_after': after,
                                       'normal_equation_relative_error': error}


def fixture():
    rng = np.random.default_rng(202610181720)
    n, m, dim = 24, 4, 3
    owner = np.arange(n) % m
    counts = np.bincount(owner)
    parent = rng.normal(size=(n, dim))
    stitched = parent+rng.normal(size=(n, dim))
    weights = rng.uniform(.1, 1., (n, n))
    weights = (weights+weights.T)/2
    weights[owner[:, None] == owner[None, :]] = 0
    laplacian = sparse.csr_matrix(np.diag(weights.sum(1))-weights)
    proposed, shift, record = source_frames(parent, stitched, owner, laplacian)
    design = list(np.diag(np.sqrt(counts)))
    targets = list(np.zeros((m, dim)))
    for i in range(n):
        for j in range(i+1, n):
            if weights[i, j] > 0:
                row = np.zeros(m)
                row[owner[i]], row[owner[j]] = np.sqrt(weights[i, j]), -np.sqrt(weights[i, j])
                design.append(row)
                targets.append(-np.sqrt(weights[i, j])*((stitched-parent)[i]-(stitched-parent)[j]))
    oracle = np.linalg.lstsq(np.asarray(design), np.asarray(targets), rcond=None)[0]
    np.testing.assert_allclose(shift, oracle, rtol=0, atol=1e-12)
    errors = [float(np.max(abs(shift-oracle)))]
    fixed, _, _ = source_frames(parent, parent, owner, laplacian)
    np.testing.assert_array_equal(fixed, parent)
    ids = [np.unique(np.r_[np.flatnonzero(owner == w), (np.arange(10)+w*3) % n]) for w in range(m)]
    aligned = [parent[x]+rng.normal(size=(len(x), dim)) for x in ids]
    terms, metadata = overlap_terms(ids, aligned, n, .5*laplacian.diagonal().sum())
    proposed, shift, record = overlap_frames(stitched, owner, terms)
    design = list(np.diag(np.sqrt(counts)))
    targets = list(np.zeros((m, dim)))
    for w, v, difference, weight in terms:
        for delta, mass in zip(difference, weight):
            row = np.zeros(m)
            row[w], row[v] = np.sqrt(mass), -np.sqrt(mass)
            design.append(row)
            targets.append(-np.sqrt(mass)*delta)
    oracle = np.linalg.lstsq(np.asarray(design), np.asarray(targets), rcond=None)[0]
    np.testing.assert_allclose(shift, oracle, rtol=0, atol=1e-12)
    errors.append(float(np.max(abs(shift-oracle))))
    exact_terms, _ = overlap_terms(ids, [parent[x] for x in ids], n, 10.)
    fixed, zero, _ = overlap_frames(parent, owner, exact_terms)
    np.testing.assert_array_equal(fixed, parent)
    for w in range(m):
        ix = np.flatnonzero(owner == w)
        np.testing.assert_allclose(proposed[ix]-proposed[ix[0]], stitched[ix]-stitched[ix[0]], rtol=0, atol=1e-12)
    return {'dense_least_squares_oracles': 2, 'maximum_shift_error': max(errors),
            'zero_disagreement_fixed_exactly': True, 'within_core_displacements_preserved': True}
