"""Independent dense rank/tie oracles for per-leaf safeguarded mixing."""
from .common import *
from . import leaf_convex_core as core
from . import adaptive_reference_core as adaptive
import numpy as np

QUAL = ROOT/'reports/leaf-convex-qualification-v1.json'


def dense(points, targets):
    scores = []
    for i, point in enumerate(points):
        distance = np.square(points-point).sum(1)
        distance[i] = np.inf
        cutoff = np.partition(distance, 14)[14]
        strict = int(np.sum(distance < cutoff)); ties = int(np.sum(distance == cutoff))
        value = 0.
        for target in targets[i]:
            if target < 0:
                continue
            assert target != i
            if distance[target] < cutoff:
                value += 1
            elif distance[target] == cutoff:
                value += (15-strict)/ties
        scores.append(value/15)
    return np.asarray(scores)


def run():
    rng = np.random.default_rng(20261025); fixtures = []; candidate_checks = 0
    for n, kind in [(32, 'random'), (48, 'duplicate'), (64, 'collapsed')]:
        source = rng.normal(size=(n, 8))
        distance = np.square(source[:, None]-source).sum(2); np.fill_diagonal(distance, np.inf)
        targets = np.argsort(distance, axis=1, kind='stable')[:, :15].astype(np.int32)
        targets[::3, 10:] = -1
        before = rng.uniform(.05, .95, size=(n, 2))
        proposals = {d: rng.uniform(.05, .95, size=(n, 2)) for d in core.DOSES}
        if kind == 'duplicate':
            for x in [before, *proposals.values()]: x[1:7] = x[0]
        if kind == 'collapsed':
            for x in [before, *proposals.values()]: x[:] = [.5, .5]
        result = core.select(before, proposals, targets, np.zeros(2), np.ones(2))
        np.testing.assert_allclose(result['baseline_scores'], dense(before, targets), rtol=0, atol=2e-16)
        expected = {name: dict(alpha=0., updates=0, score_sum=float(dense(before, targets).sum()))
                    for name in result['selections']}
        for record in result['candidates']:
            a, d = record['alpha'], record['updates']
            value = core.blend(before, proposals[d], a); score = dense(value, targets)
            np.testing.assert_allclose(record['score_sum'], score.sum(), rtol=0, atol=1e-14)
            # The scalar oracle uses the same discrete candidates, independent rank arithmetic.
            for name in expected:
                if name == 'endpoint_guard' and a != 1: continue
                if float(score.sum()) > expected[name]['score_sum']+1e-14:
                    expected[name] = dict(record)
            candidate_checks += 1
        for name in result['selections']:
            observed = result['selections'][name]
            assert (observed['alpha'], observed['updates']) == (expected[name]['alpha'], expected[name]['updates'])
            np.testing.assert_allclose(result['scores'][name], dense(result['coordinates'][name], targets), rtol=0, atol=2e-16)
        np.testing.assert_array_equal(core.blend(before, proposals[100], 0), before)
        np.testing.assert_array_equal(core.blend(before, proposals[100], 1), proposals[100])
        unchanged = core.select(before, {d: before.copy() for d in core.DOSES}, targets, np.zeros(2), np.ones(2))
        for name in unchanged['selections']:
            assert unchanged['selections'][name]['alpha'] == 0
            np.testing.assert_array_equal(unchanged['coordinates'][name], before)
        bad = {d: x.copy() for d, x in proposals.items()}; bad[100][0, 0] = 1.
        try: core.select(before, bad, targets, np.zeros(2), np.ones(2))
        except AssertionError: pass
        else: raise AssertionError('Physical upper boundary accepted')
        fixtures.append(dict(rows=n, kind=kind, missing_root_targets_count_as_misses=True,
            scalar_fractional_cutoff_oracle=True, exact_endpoint_replay=True,
            unchanged_layout_wins_exact_ties=True, half_open_boundary_rejection=True))
    immutable(QUAL, dict(status='passed', source=bind(Path(__file__)), core=bind(core.__file__),
        source_recall_core=bind(adaptive.__file__), fixtures=fixtures, candidate_oracles=candidate_checks,
        no_research_map_candidate_evaluated=True,
        mathematical_scope='Convex box membership is preserved. Discontinuous rank recall is checked at a finite grid; it is not assumed quasiconcave and no PDE invariant-domain theorem is asserted for it.',
        completed_utc=now()))
    print('Leaf convex-step qualification passed', candidate_checks, flush=True)


if __name__ == '__main__': run()
