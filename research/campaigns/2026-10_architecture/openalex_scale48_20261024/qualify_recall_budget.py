"""Check inverse budgets against exhaustive full-reference scoring."""
from .common import *
from . import recall_budget_core as core
from . import metric_profiles
from experiments.benchmark_20261019 import metrics
from experiments.benchmark_20261019.truth import array_sha256
import numpy as np


QUAL = ROOT/'reports/recall-budget-qualification-v1.json'


def run():
    rng = np.random.default_rng(251025); fixtures = []
    for collapsed in [False, True]:
        for restricted in [False, True]:
            for self_match in [False, True]:
                refs = rng.normal(size=(96, 2)); refs[3:9] = refs[2]
                if collapsed: refs[:] = 0
                queries = rng.normal(size=(7, 2))
                ids = np.arange(96, dtype=np.int64)+100
                query_ids = np.arange(7, dtype=np.int64)+1000
                if self_match: query_ids[0] = ids[0]
                truth_ids = np.concatenate([rng.choice(ids[ids != q], 16, replace=False) for q in query_ids])
                truth = dict(offsets=np.arange(0, 7*16+1, 16), ids=truth_ids,
                    weights=np.tile(np.r_[np.ones(10), np.full(6, 5/6)], 7),
                    query_ids_sha256=array_sha256(query_ids), reference_ids_set_sha256=array_sha256(ids))
                requested = np.arange(97, dtype=np.int64)
                exact = metrics.score_exact(queries, refs, query_ids, ids, truth,
                    budgets=requested.tolist(), scaled_fractions=[],
                    eligible_ref_mask=np.arange(96)%2 == 0 if restricted else None)
                actual = core.inverse(exact)
                expected = np.full(actual['budgets'].shape, -1, np.int64)
                for i in range(len(queries)):
                    for j, target in enumerate(core.TARGETS):
                        possible = np.flatnonzero(exact['recall'][i]+core.TOLERANCE >= target)
                        if len(possible): expected[i, j] = requested[possible[0]]
                np.testing.assert_array_equal(actual['budgets'], expected)
                valid = expected >= 0
                np.testing.assert_array_equal(actual['attainable'], valid)
                np.testing.assert_array_equal(actual['fractions'][valid],
                    (expected/exact['full_reference_count_after_self_exclusion'][:, None])[valid])
                np.testing.assert_allclose(core.recall_at(exact, requested), exact['recall'], rtol=0, atol=2e-15)
                fixtures.append(dict(collapsed=collapsed, restricted=restricted, self_match=self_match,
                    query_targets=int(expected.size), unavailable=int((~valid).sum()),
                    exhaustive_integer_budgets=97, minimal_integer_budget_replayed=True))
    assert core.nearest_rank(np.array([1., 3.]), 4) == [1., 3., None, None]
    assert core.nearest_rank(np.array([]), 4) == [None]*4
    assert core.nearest_rank(np.array([1., 3.]), 2) == [1., 1., 3., 3.]
    immutable(QUAL, dict(status='passed', core=bind(core.__file__), source=bind(Path(__file__)),
        inherited_rank_function=bind(metric_profiles.__file__), exact_scorer=bind(metrics.__file__),
        targets=core.TARGETS, recall_comparison_tolerance=core.TOLERANCE, fixtures=fixtures,
        full_population_fraction_denominator=True, missing_targets_preserved=True,
        unconditional_quantiles_place_unattainable_after_finite=True,
        qualification_only_no_research_scores_read=True, completed_utc=now()))
    print('Recall-budget inversion qualified:', sum(r['query_targets'] for r in fixtures), 'dense query targets', flush=True)


if __name__ == '__main__': run()
