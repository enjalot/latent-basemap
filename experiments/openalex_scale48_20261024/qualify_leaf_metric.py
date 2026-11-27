"""Independent quadratic-form and dense retrieval witnesses for chart metrics."""
from .common import *
from . import leaf_metric_core as core
from . import adaptive_reference_core as adaptive
from .qualify_leaf_orientation import dense
import numpy as np

QUAL = ROOT/'reports/leaf-metric-qualification-v1.json'


def run():
    rng = np.random.default_rng(2026102510)
    lower = np.array([[0., 0.], [.5, 0.]])
    upper = np.array([[.5, 1.], [1., 1.]])
    fixtures = []; candidates = 0
    for kind in ['random', 'duplicates', 'collapsed', 'anisotropic_truth']:
        n = 96; labels = np.repeat([0, 1], n//2).astype(np.int32)
        before = lower[labels]+(.1+.8*rng.random((n, 2)))*(upper-lower)[labels]
        if kind == 'duplicates': before[1:7] = before[0]; before[49:55] = before[48]
        if kind == 'collapsed': before[:] = (lower+upper)[labels]/2
        if kind == 'anisotropic_truth':
            truth = before.copy(); truth[:, 0] *= .5
            distance = np.square(truth[:, None]-truth).sum(2); np.fill_diagonal(distance, np.inf)
            source = np.argsort(distance, axis=1, kind='stable')[:, :15].astype(np.int32)
        else:
            source = np.array([rng.choice(np.delete(np.arange(n), i), 15, replace=False) for i in range(n)], np.int32)
            source[::3, -3:] = -1
        result = core.select(before, source, labels, lower, upper)
        np.testing.assert_allclose(result['baseline_scores'], dense(before, source), rtol=0, atol=2e-16)
        for record in result['history']:
            label = record['leaf']; rows = np.flatnonzero(labels == label)
            mapping = np.full(n, -1, np.int32); mapping[rows] = np.arange(len(rows))
            target = np.full((len(rows), 15), -1, np.int32); valid = source[rows] >= 0
            target[valid] = mapping[source[rows][valid]]
            best = {arm: (0, record['baseline_score_sum']) for arm in core.ARMS}
            for candidate in record['candidates']:
                config = core.CANDIDATES[candidate['id']]
                value, transform = core.deform(before[rows], lower[label], upper[label], config)
                total = float(dense(value, target).sum())
                np.testing.assert_allclose(total, candidate['source_recall_sum'], rtol=0, atol=1e-14)
                # Coordinate distances equal the advertised positive-definite quadratic form.
                matrix = np.array(transform['matrix']); metric = matrix.T@matrix
                assert np.linalg.eigvalsh(metric).min() > 0
                delta = before[rows][1:]-before[rows][0]
                predicted = np.einsum('ni,ij,nj->n', delta, metric, delta)
                observed = np.square(value[1:]-value[0]).sum(1)
                np.testing.assert_allclose(observed, predicted, rtol=5e-13, atol=2e-16)
                if config['id'] == 0: np.testing.assert_array_equal(value, before[rows])
                for arm in core.ARMS:
                    if arm == 'axis_metric' and config['angle'] != 0: continue
                    if total > best[arm][1]+len(rows)*core.GAIN_TOLERANCE_PER_POINT:
                        best[arm] = (config['id'], total)
                candidates += 1
            for arm in core.ARMS:
                assert record['proposed'][arm]['candidate_id'] == best[arm][0]
        for arm, value in result['arms'].items():
            np.testing.assert_allclose(value['scores'], dense(value['coordinates'], source), rtol=0, atol=2e-16)
            assert value['scores'].sum() >= result['baseline_scores'].sum()-1e-14
            assert np.all((value['coordinates'] >= lower[labels]) & (value['coordinates'] < upper[labels]))
        if kind == 'collapsed':
            assert not any(g['accepted'] for g in result['root_guards'])
            for arm in core.ARMS: np.testing.assert_array_equal(result['arms'][arm]['coordinates'], before)
        if kind == 'anisotropic_truth':
            assert result['arms']['axis_metric']['scores'].sum() > result['baseline_scores'].sum()+1
        fixtures.append(dict(kind=kind, root_rows=n, leaves=2, dense_rank_tie_oracles=True,
            finite_grid_selection_replayed=True, quadratic_form_distance_identity=True,
            whole_root_guards=result['root_guards']))
    immutable(QUAL, dict(status='passed', source=bind(Path(__file__)), core=bind(core.__file__),
        source_recall_core=bind(adaptive.__file__), dense_oracle=bind(Path(__file__).with_name('qualify_leaf_orientation.py')),
        fixtures=fixtures, candidate_oracles=candidates, candidates=core.CANDIDATES,
        no_research_map_candidate_evaluated=True, completed_utc=now()))
    print('Leaf-metric qualification passed', candidates, flush=True)


if __name__ == '__main__': run()
