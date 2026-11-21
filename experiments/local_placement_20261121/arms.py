"""T6 local placers. Every arm takes the same per-point inputs, built once by prep():

  packed (b,120) float32  Gram (D_i - x).(D_j - x) of the 15 anchors, lower triangle, exactly what micro_source10 receives
  W      (b,15,3) float64 anchor map positions, anchor 0 = nearest by similarity
  s      (b,15)   float64 cosine of x with each anchor
  gap    (b,)     float64 distance from W[:,0] to its nearest distinct centroid position (T3: tree.query(c0, k=2)[0][:, 1])

and returns (b,3) float64 positions. Constants are the plan's (guides/plan-local-placement-benchmark-20261121.md); the
choices the plan leaves open are fixed here, before any 4M score, and listed in OPEN_CHOICES.
"""
import numpy as np

from experiments.openalex_windows_20261024.source_micro_core import source_chart, TRI
from experiments.openalex_windows_20261024.scale_place_v2 import pair_sum

K = 15; RFRAC = .45; RANKW = 1 / (np.arange(K) + 1); ONES = None
TAU = .05; VOR = .90; VCAP = 1.5
UMAP_A, UMAP_B = 1.5769434603113077, 0.8950608781227859   # umap-learn find_ab_params(spread=1, min_dist=0.1)
UMAP_GAMMA, UMAP_LR0, UMAP_CLIP, UMAP_BISECT = .1, .1, 4., 40
OPEN_CHOICES = dict(
    median_gap='median over the 14 non-nearest anchors of |W_j - W_0| (the 15-anchor set)',
    voronoi='cell of W_0 among its 14 anchor neighbours only (not all centroids); radial bound 0.90 x nearest bisector along u, cap 1.5 x median_gap',
    aniso_scale='scale2 replaced by 3 x sum_i w_i ((W_i - W_0).u)^2 with the chart weights (3 = map dims, so an isotropic stencil gives ms10)',
    stress='SMACOF (Guttman) update for one free point against fixed anchors, weights 1/(r+1), target alpha*sqrt(2(1-cos)), alpha = median_j>0 |W_j-W_0|/|D_j-D_0|; radial projection into the ms-voronoi bound after every step',
    umap='p_i = exp(-max(d_i - rho,0)/sigma), d_i = |x - D_i|, rho = min d, sigma by 40-step bisection to sum p = log2(15) (UMAP smooth_knn_dist, sigma >= 1e-3 mean d); '
         'map distances in units of ell = median_gap; UMAP a,b for min_dist 0.1; attraction p_i, repulsion gamma (1-p_i) with gamma 0.1; '
         'gradient clipped at 4 per coordinate, lr 0.1 x (1 - t/10) in ell units; radial projection into the ms-voronoi bound after every step',
    cosine='s_i = x.D_i / (|x||D_i|), from the stored vectors',
)


# ---------------------------------------------------------------- inputs
def prep(Dloc, x, Wloc, gap):
    """Dloc (b,15,d) anchor vectors as stored, x (b,d) point vectors as stored. Gram exactly as T3.place."""
    z = Dloc.astype(np.float64) - x[:, None, :].astype(np.float64)
    gram = np.einsum('bid,bjd->bij', z, z, optimize=False)
    xd = x.astype(np.float64); Dd = Dloc.astype(np.float64)
    dot = np.einsum('bd,bkd->bk', xd, Dd)
    s = dot / np.maximum(np.linalg.norm(xd, axis=1)[:, None] * np.linalg.norm(Dd, axis=2), 1e-300)
    return dict(packed=gram[:, TRI[0], TRI[1]].astype(np.float32), W=np.asarray(Wloc, np.float64), s=s, gap=np.asarray(gap, np.float64))


def unpack(packed):
    g = np.zeros((len(packed), K, K), np.float64); g[:, TRI[0], TRI[1]] = packed; g[:, TRI[1], TRI[0]] = packed; return g


def ones(n):
    return np.ones((n, K), bool)


# ---------------------------------------------------------------- the chart (source_chart with free weights)
def chart_parts(g, target, weights, ridge_fraction):
    """source_micro_core.source_chart for an all-valid mask and arbitrary positive weights; returns (direction, scale2)."""
    gf = g[:, :, 0]; gff = g[:, 0, 0]
    hessian = g - gf[:, :, None] - gf[:, None, :] + gff[:, None, None]; cross_query = gff[:, None] - gf
    w = weights / pair_sum(weights).clip(1e-300)[:, None]; root = np.sqrt(w)
    system = hessian * root[:, :, None] * root[:, None, :]; trace = np.trace(system, axis1=1, axis2=2).clip(0)
    jitter = 1e-6 * np.maximum(np.trace(g, axis1=1, axis2=2) / 15, 1e-12); ridge = np.maximum(ridge_fraction * trace / (K - 1), jitter)
    system[:, np.arange(K), np.arange(K)] += ridge[:, None]
    relative = target - target[:, :1]
    coefficient = np.linalg.solve(system, root[:, :, None] * relative)
    direction = pair_sum(coefficient * (root * cross_query)[:, :, None]); scale2 = pair_sum(w * (relative * relative).sum(axis=2))
    return direction, scale2, w


def squash(d, scale2):
    return d / np.sqrt(np.maximum(scale2, 1e-24) + (d * d).sum(axis=1))[:, None]


def ball(P):
    return (RFRAC * P['gap'])[:, None]


# ---------------------------------------------------------------- Voronoi bound (shared by ms-voronoi and the iterative arms)
def median_gap(rel):
    return np.median(np.sqrt((rel[:, 1:] ** 2).sum(2)), axis=1)


def vor_bound(rel, u, cap):
    """Radial distance from W_0 along unit u to 0.90 x the nearest bisector with an anchor neighbour, capped."""
    p = np.einsum('bkc,bc->bk', rel[:, 1:], u); q = (rel[:, 1:] ** 2).sum(2)
    ok = (p > 0) & (q > 0)
    cand = np.where(ok, q / (2 * np.where(ok, p, 1.)), np.inf)
    return np.minimum(VOR * cand.min(1), cap)


def unit(v):
    n = np.sqrt((v * v).sum(1)); return np.where(n[:, None] > 0, v / np.where(n > 0, n, 1.)[:, None], 0.), n


def project(y, W0, rel, cap):
    v = y - W0; u, r = unit(v); R = vor_bound(rel, u, cap)
    f = np.where(r > R, R / np.where(r > 0, r, 1.), 1.); return W0 + v * f[:, None]


# ---------------------------------------------------------------- arms
def a_ms10(P, ridge=.1):
    o = source_chart(P['packed'], P['W'], ones(len(P['W'])), ridge)
    return P['W'][:, 0] + (RFRAC * P['gap'])[:, None] * o


def a_snap1(P):
    return P['W'][:, 0].copy()


def a_bary(P):
    a = P['s'] / TAU; a = a - a.max(1, keepdims=True); e = np.exp(a); w = e / e.sum(1, keepdims=True)
    return np.einsum('bk,bkc->bc', w, P['W'])


def a_simw(P):
    g = unpack(P['packed']); w = np.exp((P['s'] - P['s'][:, :1]) / TAU)
    d, s2, _ = chart_parts(g, P['W'], w, .1); return P['W'][:, 0] + ball(P) * squash(d, s2)


def a_lle(P):
    g = unpack(P['packed']); n = len(g); tr = np.trace(g, axis1=1, axis2=2)
    C = g.copy(); C[:, np.arange(K), np.arange(K)] += np.maximum(1e-3 * tr, 1e-12)[:, None]
    w = np.linalg.solve(C, np.ones((n, K, 1)))[:, :, 0]; w = w / w.sum(1, keepdims=True)
    rel = P['W'] - P['W'][:, :1]; d = np.einsum('bk,bkc->bc', w[:, 1:], rel[:, 1:])
    rw = np.broadcast_to(RANKW, (n, K)); rw = rw / pair_sum(rw)[:, None]; s2 = pair_sum(rw * (rel * rel).sum(2))
    return P['W'][:, 0] + ball(P) * squash(d, s2)


def a_voronoi(P):
    W = P['W']; rel = W - W[:, :1]; o = source_chart(P['packed'], W, ones(len(W)), .1)
    u, _ = unit(o); R = vor_bound(rel, u, VCAP * median_gap(rel)); return W[:, 0] + R[:, None] * o


def a_aniso(P):
    g = unpack(P['packed']); W = P['W']; rel = W - W[:, :1]
    d, _, w = chart_parts(g, W, np.broadcast_to(RANKW, (len(W), K)), .1); u, _ = unit(d)
    s2u = 3 * pair_sum(w * np.einsum('bkc,bc->bk', rel, u) ** 2)
    return W[:, 0] + ball(P) * squash(d, s2u)


def nanfree_median(x, ok):
    """Row median of x over entries where ok (0 where a row has none)."""
    v = np.sort(np.where(ok, x, np.inf), axis=1); k = ok.sum(1); lo = np.maximum((k - 1) // 2, 0); hi = np.maximum(k // 2, 0)
    m = .5 * (np.take_along_axis(v, lo[:, None], 1)[:, 0] + np.take_along_axis(v, hi[:, None], 1)[:, 0])
    return np.where(k > 0, m, 0.)


def a_stress(P, steps):
    g = unpack(P['packed']); W = P['W']; W0 = W[:, 0]; rel = W - W[:, :1]; cap = VCAP * median_gap(rel)
    h = np.maximum(g[:, np.arange(K), np.arange(K)] - 2 * g[:, :, 0] + g[:, :1, 0], 0)   # |D_i - D_0|^2
    src = np.sqrt(h[:, 1:]); mapd = np.sqrt((rel[:, 1:] ** 2).sum(2)); ok = src > 1e-12
    alpha = nanfree_median(mapd / np.where(ok, src, 1.), ok)
    delta = alpha[:, None] * np.sqrt(np.maximum(2 * (1 - P['s']), 0))
    v = RANKW / RANKW.sum(); y = a_ms10(P)
    for _ in range(steps):
        diff = y[:, None] - W; dist = np.sqrt((diff * diff).sum(2))
        f = np.where(dist > 0, delta / np.where(dist > 0, dist, 1.), 0.)
        y = np.einsum('k,bkc->bc', v, W + f[:, :, None] * diff)
        y = project(y, W0, rel, cap)
    return y


def calibrate(d, target=np.log2(K)):
    rho = d.min(1, keepdims=True); e = np.maximum(d - rho, 0); n = len(d)
    lo = np.zeros(n); hi = np.full(n, np.inf); mid = np.ones(n)
    for _ in range(UMAP_BISECT):
        ps = np.exp(-e / mid[:, None]).sum(1); big = ps > target
        hi = np.where(big, mid, hi); lo = np.where(big, lo, mid)
        mid = np.where(np.isinf(hi), mid * 2, .5 * (lo + hi))
    sigma = np.maximum(mid, 1e-3 * d.mean(1))
    return np.exp(-e / sigma[:, None])


def a_umap(P, steps=10):
    g = unpack(P['packed']); W = P['W']; W0 = W[:, 0]; rel = W - W[:, :1]; ell = median_gap(rel); cap = VCAP * ell
    p = calibrate(np.sqrt(np.maximum(g[:, np.arange(K), np.arange(K)], 0)))
    y = a_ms10(P); live = ell > 0; L = np.where(live, ell, 1.)[:, None]; A = rel / L[:, :, None]; a, b = UMAP_A, UMAP_B
    for t in range(steps):
        Y = (y - W0) / L; diff = Y[:, None] - A; u2 = (diff * diff).sum(2); pos = u2 > 0; u2s = np.where(pos, u2, 1.)
        att = np.where(pos, p * 2 * a * b * u2s ** (b - 1) / (1 + a * u2s ** b), 0.)
        rep = UMAP_GAMMA * (1 - p) * 2 * b / ((.001 + u2) * (1 + a * u2 ** b))
        grad = np.clip(((att - rep)[:, :, None] * diff).sum(1), -UMAP_CLIP, UMAP_CLIP)
        Y = Y - UMAP_LR0 * (1 - t / steps) * grad
        y = np.where(live[:, None], project(W0 + L * Y, W0, rel, cap), y)
    return y


ARMS = {
    'ms10': a_ms10,
    'snap1': a_snap1,
    'bary-sim': a_bary,
    'ms-r01': lambda P: a_ms10(P, .01),
    'ms-r03': lambda P: a_ms10(P, .03),
    'ms-r30': lambda P: a_ms10(P, .30),
    'ms-simw': a_simw,
    'ms-lle': a_lle,
    'ms-voronoi': a_voronoi,
    'ms-aniso': a_aniso,
    'opt-stress5': lambda P: a_stress(P, 5),
    'opt-stress15': lambda P: a_stress(P, 15),
    'opt-umap10': a_umap,
}
ORDER = tuple(ARMS)


def bound_excess(arm, P, Y):
    """How far each output leaves its declared cell bound (<= 0 means inside). Relative to the bound radius."""
    W = P['W']; W0 = W[:, 0]; v = Y - W0; u, r = unit(v); rel = W - W[:, :1]
    if arm == 'snap1':
        return r
    if arm == 'bary-sim':
        R = np.sqrt((rel ** 2).sum(2)).max(1)
    elif arm in ('ms-voronoi', 'opt-stress5', 'opt-stress15', 'opt-umap10'):
        R = vor_bound(rel, u, VCAP * median_gap(rel))
    else:
        R = RFRAC * P['gap']
    return r - R


def escaped(arm, P, Y):
    """Rows outside the declared bound beyond float64 rounding of positions (1e-9 relative to the bound, 1e-12 of |W_0|)."""
    W0 = P['W'][:, 0]; ex = bound_excess(arm, P, Y); R = np.sqrt(((Y - W0) ** 2).sum(1)) - ex
    return ex > 1e-9 * np.abs(R) + 1e-12 * (1 + np.sqrt((W0 * W0).sum(1)))
