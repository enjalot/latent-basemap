"""Dense rank/tie and exhaustive local-choice witnesses for tile orientations."""
from .common import *
from . import leaf_orientation_core as core
from . import adaptive_reference_core as adaptive
import numpy as np

QUAL = ROOT/'reports/leaf-orientation-qualification-v1.json'


def dense(points, source):
    result = np.zeros(len(points))
    for row in range(len(points)):
        delta = points-points[row]
        distance = delta[:, 0]**2+delta[:, 1]**2
        distance[row] = np.inf
        cutoff = np.partition(distance, 14)[14]
        strict = distance < cutoff; ties = distance == cutoff
        weight = (15-strict.sum())/ties.sum()
        for target in source[row]:
            if target >= 0:
                result[row] += (1. if strict[target] else weight if ties[target] else 0.)/15
    return result


def run():
    rng = np.random.default_rng(2026102509); fixtures = []; candidates = 0
    lower = np.array([[0., 0.], [.5, 0.]])
    upper = np.array([[.5, 1.], [1., 1.]])
    for kind in ['random', 'duplicates', 'collapsed', 'boundary']:
        n = 64; labels = np.repeat([0, 1], n//2).astype(np.int32)
        before = lower[labels]+(.1+.8*rng.random((n, 2)))*(upper-lower)[labels]
        if kind == 'duplicates':
            before[1:7] = before[0]; before[33:39] = before[32]
        if kind == 'collapsed':
            before[:] = (lower+upper)[labels]/2
        if kind == 'boundary':
            before[0, 0] = lower[0, 0]
        # Rank targets deliberately span leaves; missing targets remain misses.
        source = np.array([rng.choice(np.delete(np.arange(n), i), 15, replace=False) for i in range(n)], np.int32)
        source[::3, -3:] = -1
        result = core.select(before, source, labels, lower, upper)
        np.testing.assert_allclose(result['baseline_scores'], dense(before, source), rtol=0, atol=2e-16)
        current = before.copy(); current_scores = dense(current, source)
        for event in result['history']:
            leaf = event['leaf']; rows = np.flatnonzero(labels == leaf)
            best = event['before']; best_sum = float(current_scores.sum())
            for candidate in event['candidates']:
                orientation = candidate['orientation']
                proposal = core.reflect(before[rows], lower[leaf], upper[leaf], orientation)
                assert proposal is not None
                trial = current.copy(); trial[rows] = proposal
                score = dense(trial, source); total = float(score.sum())
                np.testing.assert_allclose(total, candidate['score_sum'], rtol=0, atol=1e-14)
                if total > best_sum+n*core.GAIN_TOLERANCE_PER_POINT:
                    best = orientation; best_sum = total
                candidates += 1
            assert best == event['after']
            current[rows] = core.reflect(before[rows], lower[leaf], upper[leaf], best)
            current_scores = dense(current, source)
        for arm, value in result['arms'].items():
            np.testing.assert_allclose(value['scores'], dense(value['coordinates'], source), rtol=0, atol=2e-16)
            assert value['scores'].sum() >= result['baseline_scores'].sum()-1e-14
        if kind == 'collapsed':
            assert all(e['after'] == 0 for e in result['history'])
        if kind == 'boundary':
            assert any(r['reason'] == 'half_open_boundary' for r in result['candidate_rejections'])
        fixtures.append(dict(kind=kind, root_rows=n, leaves=2, dense_rank_tie_oracle=True,
            sequential_choices_replayed=True, missing_targets_remain_misses=True,
            accepted_orientations_preserve_within_leaf_scores=True,
            rejections=result['candidate_rejections']))
    immutable(QUAL, dict(status='passed', source=bind(Path(__file__)), core=bind(core.__file__),
        source_recall_core=bind(adaptive.__file__), fixtures=fixtures, candidate_oracles=candidates,
        no_research_map_candidate_evaluated=True,
        scope='Two finite discrete sweeps, not convergence or a globally optimal orientation. Reflections preserve distances algebraically; native floating-point within-leaf source recall is separately required to remain bitwise identical.',
        completed_utc=now()))
    print('Leaf-orientation qualification passed', candidates, flush=True)


if __name__ == '__main__': run()
