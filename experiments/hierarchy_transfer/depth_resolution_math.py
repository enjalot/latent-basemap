"""Frozen definitions for the exploratory 16-to-64 region comparison."""
from pathlib import Path
import numpy as np
from common import H, guard, read, sha
from score_math import map_recall, audit

PREFIX = 'depth-resolution-'
PART16 = 'parent263_local100'
N = 262144
Q = 2048
BUDGETS = [15, 250, 2000, 16000]
SEED = 202610196500
PANELS = ['monet-clip512', 'monet-dino1536', 'openalex', 'jina-fineweb']
PAIRS = [('fine64_refit', 'fine16'), ('fine64_route_only', 'fine16'),
         ('fine64_refit', 'fine64_route_only'), ('policy64', 'policy16'),
         ('policy64', 'flat413'), ('policy_three', 'policy16'),
         ('policy_three', 'flat563'), ('flat563', 'flat413')]


class Inputs:
    def __init__(self): self.bindings = {}

    def bind(self, path, expected=None):
        path = Path(path)
        if str(path) not in self.bindings: self.bindings[str(path)] = sha(path)
        if expected is not None: assert self.bindings[str(path)] == expected, str(path)
        return self.bindings[str(path)]

    def receipt(self, root):
        self.bind(root/'complete.json'); record = read(root/'complete.json')
        assert record['status'] == 'complete'
        return record

    def array(self, root, name, receipt=None, mmap=False):
        receipt = self.receipt(root) if receipt is None else receipt
        self.bind(root/name, receipt['files'][name])
        return np.load(root/name, mmap_mode='r' if mmap else None)


def nested_route(owner64, global_neighbors, route16):
    assert len(owner64) == N and np.all((owner64 >= 0) & (owner64 < 64))
    labels = owner64[global_neighbors[:, :15]]
    counts = np.column_stack([(labels == 4*route16[:, None]+child).sum(1)
                              for child in range(4)])
    assert np.all(counts.sum(1) > 0)
    result = (4*route16.astype(np.int32)+counts.argmax(1)).astype(np.uint8)
    np.testing.assert_array_equal(result//4, route16)
    return result, counts


def columns():
    return [dict(candidate=candidate, control=control, budget=budget)
            for candidate, control in PAIRS for budget in BUDGETS]


def contrasts(scores):
    return np.column_stack([scores[c['candidate']][:, BUDGETS.index(c['budget'])]
                            - scores[c['control']][:, BUDGETS.index(c['budget'])]
                           for c in columns()])


def routed_scores(points, route, truth, witnesses=2):
    assert len(points) == len(route) == N+Q
    ip, ids, mass = truth
    scores = np.zeros((Q, len(BUDGETS))); coverage = np.zeros(Q)
    seen = np.zeros(Q, np.uint8); receipts = []
    for window in sorted(np.unique(route).tolist()):
        guard()
        refs = np.flatnonzero(route[:N] == window)
        qids = np.flatnonzero(route[N:] == window)
        if not len(qids): continue
        inverse = np.full(N, -1, np.int32); inverse[refs] = np.arange(len(refs))
        ix, weight, offsets = [], [], [0]
        for q in qids:
            lo, hi = ip[q:q+2]; mapped = inverse[ids[lo:hi]]; keep = mapped >= 0
            ix.extend(mapped[keep]); weight.extend(mass[lo:hi][keep]); offsets.append(len(ix))
            coverage[q] = mass[lo:hi][keep].sum()/15
        if len(refs):
            localtruth = (np.asarray(offsets, np.int64), np.asarray(ix, np.int32), np.asarray(weight, np.float64))
            budgets = [min(b, len(refs)) for b in BUDGETS]
            values, ties = map_recall(points[refs], points[N+qids], *localtruth, workers=2, budgets=budgets)
            witness = audit(points[refs], points[N+qids], *localtruth, values,
                            count=min(witnesses, len(qids)), budgets=budgets)
            scores[qids] = values
        else:
            budgets = [0]*4; ties = None; witness = {'empty_view_all_truth_missed': True}
        seen[qids] += 1
        receipts.append(dict(window=int(window), references=len(refs), queries=len(qids),
                             requested_budgets=BUDGETS, effective_budgets=budgets,
                             ties=ties, scalar_witnesses=witness))
    assert np.all(seen == 1) and np.all(scores <= coverage[:, None]+1e-13)
    assert np.all(np.diff(scores, axis=1) >= -1e-13)
    return scores, coverage, receipts


def bytes_guard():
    guard(); seen = set(); total = 0
    for root in H.glob(PREFIX+'*-v1'):
        if not root.is_dir(): continue
        for path in root.rglob('*'):
            if path.is_file():
                stat = path.stat(); key = (stat.st_dev, stat.st_ino)
                if key not in seen: total += stat.st_blocks*512; seen.add(key)
    assert total < 2.6*2**30, 'Depth experiment 2.6 GiB incremental cap'
    return total


def qualify():
    from scaled_math import route_majority
    from layout import partition
    rng = np.random.default_rng(SEED); checks = []
    owner64 = np.arange(N, dtype=np.int32) % 64
    nn = rng.integers(0, N, size=(256, 30), dtype=np.int32)
    # Include all-child ties and an ancestor whose total vote wins without
    # containing the global winning child. Parent-first routing is intentional.
    nn[0, :15] = np.asarray([0, 1, 2, 3]*3+[4, 5, 6])
    nn[1, :15] = np.asarray([0, 1, 2, 3, 0, 1, 4, 4, 4, 4, 8, 8, 8, 8, 12])
    ancestor, _ = route_majority(owner64//4, nn)
    route, _ = nested_route(owner64, nn, ancestor)
    for i in range(len(nn)):
        allowed = range(4*int(ancestor[i]), 4*int(ancestor[i])+4)
        expected = sorted(allowed, key=lambda w: (-sum(owner64[j] == w for j in nn[i, :15]), w))[0]
        assert int(route[i]) == expected
    assert route[0] == 0 and ancestor[1] == 0 and route[1] == 0
    for dimension in [2, 3]:
        points = rng.normal(size=(1024, dimension)).astype(np.float32)
        points[:24] = 0  # stable tie splitting and halo order
        old, first = partition(points, children=16)
        new, second = partition(points, children=64)
        np.testing.assert_array_equal(new//4, old)
        for w, window in enumerate(second):
            assert len(window['core']) == 16 and len(window['ids']) == 24
            assert len(set(window['ids'].tolist())) == 24
            assert np.all(new[window['core']] == w)
        checks.append(dict(dimension=dimension, all64_nested_cores=True, coordinate_ties_included=True))
    return dict(status='passed', independent_nested_router_rows=256, nested_partition_cases=checks,
                scoring_kernel='unchanged score_math with global source15 denominator',
                no_new_fit_or_quality_read=True)
