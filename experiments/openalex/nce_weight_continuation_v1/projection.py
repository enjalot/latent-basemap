"""A similarity fit uses training anchors only; the final cap uses native coordinates."""
import numpy as np
from totalcap import totalcap, scalar_cap


def similarity(source, target):
    x, y = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    assert x.shape == y.shape and x.ndim == 2 and np.isfinite(x).all() and np.isfinite(y).all()
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x-mx, y-my
    variance = float(np.einsum('ij,ij->', xc, xc))
    if variance <= 1e-20:
        rotation, scale, collapsed = np.eye(x.shape[1]), 1., True
    else:
        u, s, vt = np.linalg.svd(xc.T @ yc)
        rotation, scale, collapsed = u @ vt, float(s.sum()/variance), False
        if scale <= 0:
            rotation, scale, collapsed = np.eye(x.shape[1]), 1., True
    shift = my-scale*mx @ rotation
    return {'rotation': rotation.tolist(), 'scale': scale, 'translation': shift.tolist(),
            'source_centered_sum_squares': variance, 'degenerate_fallback': collapsed,
            'reflection_allowed': True, 'training_rows': len(x)}


def transform(points, fit):
    return (fit['scale']*np.asarray(points,dtype=np.float64) @ np.array(fit['rotation'])+
            np.array(fit['translation'])).astype(np.float32)


def qualify_geometry():
    rng = np.random.default_rng(2026101825)
    rows = []
    for d in [2,3]:
        x = rng.normal(size=(257,d))
        q, _ = np.linalg.qr(rng.normal(size=(d,d)))
        q[:,0] *= -1
        shift = rng.normal(size=d)
        expected = 2.7*x@q+shift
        fit = similarity(x,expected)
        assert abs(fit['scale']-2.7) < 1e-12
        np.testing.assert_allclose(fit['rotation'],q,atol=1e-12,rtol=0)
        np.testing.assert_allclose(fit['translation'],shift,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(transform(x,fit),expected.astype(np.float32))
        collapsed = similarity(np.zeros_like(x),expected)
        assert collapsed['degenerate_fallback'] and collapsed['scale'] == 1
        base, proposed = rng.normal(size=(513,d)).astype(np.float32), (10*rng.normal(size=(513,d))).astype(np.float32)
        capped, active = totalcap(base,proposed)
        np.testing.assert_array_equal(capped,scalar_cap(base,proposed))
        np.testing.assert_array_equal(capped[~active], proposed[~active])
        assert np.max(np.linalg.norm(capped.astype(np.float64)-base,axis=1)) <= 5
        rows.append({'dimension': d, 'known_similarity_exact_after_FP32': True,
                     'scalar_cap_exact': True,'collapse_fallback_passed': True})
    return rows
