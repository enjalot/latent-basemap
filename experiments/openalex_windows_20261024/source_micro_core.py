"""Anchored ridge deformation from source-space Gram stencils into tiny cells."""
import numpy as np
from .scale_place_v2 import pair_sum

TRI = np.tril_indices(15)


def source_chart(packed, target, mask, ridge_fraction=.01):
    n = len(packed)
    gram = np.zeros((n, 15, 15), np.float64)
    gram[:, TRI[0], TRI[1]] = packed
    gram[:, TRI[1], TRI[0]] = packed
    rows = np.arange(n)
    first = np.argmax(mask, axis=1)
    # Stored Gram is (source_i-query) dot (source_j-query).
    gf = gram[rows, :, first]
    gff = gram[rows, first, first]
    hessian = gram-gf[:, :, None]-gf[:, None, :]+gff[:, None, None]
    cross_query = gff[:, None]-gf
    weights = mask/(np.arange(15)[None, :]+1)
    weights /= pair_sum(weights).clip(1e-300)[:, None]
    root = np.sqrt(weights)
    system = hessian*root[:, :, None]*root[:, None, :]
    trace = np.trace(system, axis1=1, axis2=2).clip(0)
    rank_bound = np.maximum(mask.sum(axis=1)-1, 1)
    # A fixed tiny jitter covers FP32 Gram subtraction in duplicate fixtures.
    jitter = 1e-6*np.maximum(np.trace(gram, axis1=1, axis2=2)/15, 1e-12)
    ridge = np.maximum(ridge_fraction*trace/rank_bound, jitter)
    system[:, np.arange(15), np.arange(15)] += ridge[:, None]
    relative = target-target[rows, first, None]
    coefficient = np.linalg.solve(system, root[:, :, None]*relative)
    direction = pair_sum(coefficient*(root*cross_query)[:, :, None])
    scale2 = pair_sum(weights*(relative*relative).sum(axis=2))
    return direction/np.sqrt(np.maximum(scale2, 1e-24)+(direction*direction).sum(axis=1))[:, None]


def qualify():
    from .common import ROOT, bind, write, Path, now
    rng = np.random.default_rng(20261024)
    errors = []
    # Compare dual15 systems with independently formed primal23 systems.
    source = rng.normal(size=(33, 15, 23))
    query = rng.normal(size=(33, 23))
    target = rng.normal(size=(33, 15, 2))
    source[2, 1:] = source[2, :1]
    query[3] = source[3, 0]
    mask = rng.random((33, 15)) > .3
    mask[0] = False
    mask[1] = False; mask[1, 5] = True
    z = source-query[:, None]
    gram = np.einsum('bid,bjd->bij', z, z)
    packed = gram[:, TRI[0], TRI[1]]
    for fraction in (.01, .1):
        result = source_chart(packed, target, mask, fraction)
        assert np.isfinite(result).all() and (np.linalg.norm(result, axis=1) <= 1+1e-14).all()
        np.testing.assert_array_equal(source_chart(packed[::-1], target[::-1], mask[::-1], fraction), result[::-1])
        for row in range(len(query)):
            np.testing.assert_array_equal(source_chart(packed[row:row+1], target[row:row+1], mask[row:row+1], fraction)[0], result[row])
            first = int(np.argmax(mask[row]))
            u = source[row]-source[row, first]
            v = target[row]-target[row, first]
            q = query[row]-source[row, first]
            w = mask[row]/(np.arange(15)+1)
            w /= max(sum(w), 1e-300)
            a = sum(w[i]*np.outer(u[i], u[i]) for i in range(15))
            c = sum(w[i]*np.outer(u[i], v[i]) for i in range(15))
            ridge = max(fraction*np.trace(a)/max(mask[row].sum()-1, 1), 1e-6*max(np.trace(gram[row])/15, 1e-12))
            d = q@np.linalg.solve(a+ridge*np.eye(23), c)
            scale2 = sum(w[i]*sum(v[i]**2) for i in range(15))
            expected = d/np.sqrt(max(scale2, 1e-24)+sum(d*d))
            errors.append(float(abs(result[row]-expected).max()))
            np.testing.assert_allclose(result[row], expected, atol=3e-8, rtol=0)
        # Actual feature storage is FP32, including duplicate source anchors.
        quantized = source_chart(packed.astype(np.float32), target, mask, fraction)
        assert np.isfinite(quantized).all() and (np.linalg.norm(quantized, axis=1) <= 1+1e-14).all()
    original = ROOT/'reports/round15-microchart-qualification-v1.json'
    write(ROOT/'reports/round20-source-chart-qualification-v1.json', dict(status='passed',
        dual_primal_max_abs_error=max(errors), independent_requests_bitwise=True,
        no_owner_single_anchor_duplicate_and_exact_anchor_fixtures=True, normalized_residual_bounded=True,
        core=bind(Path(__file__)), inherited_microchart_qualification=bind(original),
        registration=bind(ROOT/'registrations/round20-v1.json'), completed_utc=now()))
    print('SOURCE MICROCHART QUALIFIED', max(errors), flush=True)


if __name__ == '__main__':
    qualify()
