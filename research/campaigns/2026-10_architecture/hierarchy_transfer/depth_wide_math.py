"""Fixed depth comparison on a nested million-reference population."""
from pathlib import Path
import numpy as np
from common import H, guard, read, sha
from depth_resolution_math import Inputs, PAIRS, PANELS, nested_route
from score_math import map_recall, audit

PREFIX = 'depth-wide-'
OLD, NREF, Q = 262144, 1048576, 2048
BUDGETS = [15, 250, 2000, 16000, 64000]
SEED = 202610196600
UPY = '/data/latent-basemap/umap06dev-env/bin/python'
TRUTH = ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']


def columns():
    return [dict(candidate=c, control=k, budget=b) for c, k in PAIRS for b in BUDGETS]


def contrasts(scores):
    return np.column_stack([scores[c['candidate']][:, BUDGETS.index(c['budget'])]
                            - scores[c['control']][:, BUDGETS.index(c['budget'])]
                           for c in columns()])


def completed(a, name):
    root = H/name
    a.bind(root/'terminal.json'); terminal = read(root/'terminal.json')
    assert terminal['status'] == 'complete' and terminal['returncode'] == 0
    a.bind(root/'summary.json', terminal['summary_sha256'])
    return root, read(root/'summary.json'), terminal


def allocated(roots):
    seen, total = set(), 0
    for root in roots:
        for path in root.rglob('*'):
            if path.is_file():
                s = path.stat(); key = (s.st_dev, s.st_ino)
                if key not in seen:
                    total += s.st_blocks*512; seen.add(key)
    return total


def bytes_guard(admission=False):
    guard()
    used = allocated([p for p in H.glob(PREFIX+'*') if p.is_dir()])
    assert used < .4*2**30, 'Depth-wide 0.4GiB artifact cap'
    if admission:
        total = allocated([H])
        # Remaining wide allowance plus100MiB for the already-running main
        # audit/report and closure. The whole-campaign monitor remains active.
        assert total + max(0, .4*2**30-used) + 100*2**20 < 80*2**30
        return dict(campaign_bytes=total, wide_bytes=used,
                    wide_allowance_bytes=int(.4*2**30), other_closure_reserve_bytes=100*2**20)
    return used


def routed_scores(points, route, truth, nref=NREF, budgets=BUDGETS, witnesses=2):
    nq = len(points)-nref
    assert len(points) == len(route) and nq == len(truth[0])-1
    ip, ids, mass = truth
    values = np.zeros((nq, len(budgets))); coverage = np.zeros(nq)
    seen = np.zeros(nq, np.uint8); checks = []
    for window in np.unique(route):
        guard(); refs = np.flatnonzero(route[:nref] == window)
        qids = np.flatnonzero(route[nref:] == window)
        if not len(qids): continue
        inverse = np.full(nref, -1, np.int32); inverse[refs] = np.arange(len(refs))
        offsets, selected, weights = [0], [], []
        for q in qids:
            lo, hi = ip[q:q+2]; local = inverse[ids[lo:hi]]; keep = local >= 0
            selected.extend(local[keep]); weights.extend(mass[lo:hi][keep]); offsets.append(len(selected))
            coverage[q] = mass[lo:hi][keep].sum()/15
        effective = [min(b, len(refs)) for b in budgets]
        if len(refs):
            localtruth = (np.asarray(offsets, np.int64), np.asarray(selected, np.int32), np.asarray(weights, np.float64))
            v, ties = map_recall(points[refs], points[nref+qids], *localtruth, workers=2, budgets=effective)
            check = audit(points[refs], points[nref+qids], *localtruth, v,
                          count=min(witnesses, len(qids)), budgets=effective)
            values[qids] = v
        else: ties, check = None, {'empty_view_all_truth_missed': True}
        seen[qids] += 1
        checks.append(dict(window=int(window), references=len(refs), queries=len(qids),
                           requested_budgets=budgets, effective_budgets=effective,
                           ties=ties, geometry_witnesses=check))
    assert np.all(seen == 1) and np.all(values <= coverage[:, None]+1e-13)
    assert np.all(np.diff(values, axis=1) >= -1e-13)
    return values, coverage, checks


def scalar_geometry(points, route, truth, scores, nref=NREF, budgets=BUDGETS, count=32):
    import math
    nq = len(points)-nref; ip, ids, mass = truth
    chosen = np.unique(np.linspace(0, nq-1, min(count, nq)).astype(int)); maximum = 0.
    for q in chosen:
        refs = np.arange(nref) if route is None else np.flatnonzero(route[:nref] == route[nref+q])
        lo, hi = ip[q:q+2]
        if not len(refs):
            np.testing.assert_array_equal(scores[q], 0); continue
        d = np.sqrt(np.sum((points[refs].astype(np.float64)-points[nref+q].astype(np.float64))**2, axis=1))
        for j, b in enumerate(budgets):
            b = min(b, len(refs)); cutoff = float(np.partition(d, b-1)[b-1])
            epsilon = 8*np.finfo(float).eps*max(1., cutoff)
            below = np.count_nonzero(d <= cutoff-epsilon) if cutoff >= epsilon else 0
            boundary = np.count_nonzero(d <= cutoff+epsilon)-below; share = (b-below)/boundary
            terms = []
            for idx, weight in zip(ids[lo:hi], mass[lo:hi]):
                p = np.searchsorted(refs, idx)
                if p < len(refs) and refs[p] == idx:
                    credit = 1. if d[p] <= cutoff-epsilon else share if d[p] <= cutoff+epsilon else 0.
                    terms.append(float(weight)*credit)
            maximum = max(maximum, abs(math.fsum(terms)/15-float(scores[q, j])))
    assert maximum <= 1e-13
    return dict(witnesses=chosen.tolist(), score_cells=len(chosen)*len(budgets), maximum_error=maximum)


def qualify():
    rng = np.random.default_rng(SEED); nref, nq = 41, 7; records = []
    truth = (np.arange(0, (nq+1)*30, 30, dtype=np.int64),
             np.tile(np.arange(30, dtype=np.int32), nq), np.full(nq*30, .5))
    route = np.r_[np.arange(nref) % 4, [0, 1, 2, 3, 4, 0, 1]].astype(np.uint8)
    for dimension in [2, 3]:
        for tied in [False, True]:
            points = rng.normal(size=(nref+nq, dimension)).astype(np.float32)
            if tied: points[:] = 0
            scores, coverage, _ = routed_scores(points, route, truth, nref=nref)
            witness = scalar_geometry(points, route, truth, scores, nref=nref, count=nq)
            for q in range(nq):
                expected = sum(.5 for i in range(30) if route[i] == route[nref+q])/15
                assert abs(coverage[q]-expected) < 1e-13
                if tied:
                    count = int(np.sum(route[:nref] == route[nref+q]))
                    np.testing.assert_allclose(scores[q], [expected*min(b, count)/count if count else 0 for b in BUDGETS], atol=1e-13, rtol=0)
            records.append(dict(dimension=dimension, tied=tied, **witness))
    assert len(columns()) == 40
    return dict(status='passed', cases=records, score_cells=140, fractional_source_ties=True,
                capped_budgets=True, empty_reference_view=True, global15_denominator=True,
                new_fit_or_quality_read=False)
