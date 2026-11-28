"""Analytic counterexamples for recall budgets, cutoff ties and density collapse."""
from .common import *
from experiments.benchmark_20261019 import metrics
from experiments.benchmark_20261019.truth import array_sha256
from experiments.metrics.density_v3 import low_d_radii, spearman, DensityV3Error
import numpy as np


def truth(qi, ri, ids, weights=None):
    ids = np.asarray(ids, np.int64)
    return dict(offsets=np.array([0, len(ids)], np.int64), ids=ids,
                weights=np.ones(len(ids)) if weights is None else np.asarray(weights, np.float64),
                query_ids_sha256=array_sha256(qi), reference_ids_set_sha256=array_sha256(np.sort(ri)))


def score(*args, **kwargs):
    return metrics.score_exact(*args, scaled_fractions=metrics.SCALED_FRACTIONS, **kwargs)


def run():
    n = 10000
    ri = np.arange(n, dtype=np.int64)
    qi = np.array([n+1], np.int64)
    refs = np.zeros((n, 2))
    query = np.zeros((1, 2))
    t = truth(qi, ri, np.r_[np.arange(10), np.arange(5000, 5005)])
    collapsed = score(query, refs, qi, ri, t)
    np.testing.assert_allclose(collapsed['recall'][0], collapsed['actual_budget'][0]/n, rtol=0, atol=1e-15)
    eligible = ri < 5000
    restricted = score(query, refs, qi, ri, t, eligible_ref_mask=eligible)
    assert restricted['requested_budget'][0, 4] == 10
    assert restricted['eligible_reference_count'][0] == 5000
    assert restricted['full_reference_count_after_self_exclusion'][0] == 10000
    np.testing.assert_allclose(restricted['coverage'], [10/15], atol=1e-15, rtol=0)
    np.testing.assert_allclose(restricted['recall'][0], (10/15)*restricted['actual_budget'][0]/5000, atol=1e-15, rtol=0)
    qs = np.array([0], np.int64)
    ts = truth(qs, ri, np.r_[np.arange(1, 11), np.arange(5000, 5005)])
    self_score = score(query, refs, qs, ri, ts, eligible_ref_mask=eligible)
    assert self_score['full_reference_count_after_self_exclusion'][0] == n-1
    assert self_score['eligible_reference_count'][0] == 4999
    np.testing.assert_allclose(self_score['recall'][0], (10/15)*self_score['actual_budget'][0]/4999, atol=1e-15, rtol=0)
    # Thirty equal source-cutoff neighbors each carry half a source-neighbor unit.
    tt = truth(qi, ri, np.arange(30), np.full(30, .5))
    source_ties = score(query, refs, qi, ri, tt)
    np.testing.assert_allclose(source_ties['recall'], collapsed['recall'], atol=1e-15, rtol=0)
    rng = np.random.default_rng(77)
    small = rng.normal(size=(97, 2))
    sq = rng.normal(size=(1, 2))
    si = np.arange(97, dtype=np.int64)
    sti = np.argsort(((small-sq)**2).sum(axis=1))[:15]
    st = truth(qi, si, sti)
    faithful = score(sq, small, qi, si, st)
    transformed = score(8*sq[:, ::-1], 8*small[:, ::-1], qi, si, st)
    np.testing.assert_array_equal(faithful['recall'], transformed['recall'])
    assert faithful['recall'][0, 0] == 1
    order = rng.permutation(len(si))
    permuted = score(sq, small[order], qi, si[order], st)
    np.testing.assert_array_equal(faithful['recall'], permuted['recall'])
    anchor = np.arange(40)
    radii = low_d_radii(small, anchor, threads=1)
    scaled = low_d_radii(8*small[:, ::-1], anchor, threads=1)
    np.testing.assert_allclose(scaled, 8*radii, atol=1e-14, rtol=1e-14)
    assert abs(spearman(radii, scaled)-1) < 1e-14
    zero = low_d_radii(np.zeros_like(small), anchor, threads=1)
    assert not zero.any()
    try:
        spearman(radii, zero)
    except DensityV3Error as error:
        undefined = str(error)
    else:
        raise AssertionError('collapsed map density must be explicitly undefined')
    p = ROOT/'reports/metric-semantics-v1.json'
    write(p, dict(status='passed', complete_map_collapse_matches_random_tie_expectation=True,
        fractional_source_cutoff_ties=True, self_exclusion_both_populations=True,
        restricted_view_preserves_full_population_fraction=True,
        faithful_map_B15_equals_one=True, reference_order_invariant=True,
        isometric_and_uniform_scale_invariance=True, density_collapse_explicitly_undefined=undefined,
        collapsed_means=collapsed['recall'][0].tolist(), restricted_means=restricted['recall'][0].tolist(),
        restricted_requested=restricted['requested_budget'][0].tolist(), restricted_coverage=float(restricted['coverage'][0]),
        metrics_core=bind(REPO/'experiments/benchmark_20261019/metrics.py'),
        density_core=bind(REPO/'experiments/metrics/density_v3.py'), source=bind(Path(__file__)), completed_utc=now()))
    old = ROOT/'reports/inherited-six-budget-metrics-v1.json'
    immutable(ROOT/'reports/inherited-six-budget-definition-correction-v2.json', dict(status='complete',
        supersedes_definition_only=bind(old), numerical_arrays_unchanged=True,
        corrected_ffr_definition='Source top15 recall at requested budgets round_half_up(fraction * full_reference_count_after_stable_ID_self_exclusion); actual budget clipped to eligible view count. Fractions .0001,.001,.01; historical primary FFR=.001.',
        reason='The initial inventory prose incorrectly said eligible reference fractions; the bound scorer already used the full reference population.',
        qualification=bind(p), corrected_utc=now()))
    print('METRIC SEMANTICS PASSED', restricted['requested_budget'][0].tolist(), flush=True)


if __name__ == '__main__':
    run()
