"""Repair only the qualification oracle for zero-coverage diagnostic neighbors."""
from .common import *
from . import window_population as study, hierarchy_execution_v2 as precedent
from .hierarchy_evaluate import measured_score, eligible
from .hierarchy_score_ids_v3 import canonical_subtruth
from .jobs import spec, enqueue
from experiments.universality_capacity_20261028 import profiles
from experiments.benchmark_20261019 import metrics, truth
import numpy as np
import sys, time

REG = ROOT/'registrations/hierarchy-window-population-qualification-v2.json'
QUAL = ROOT/'reports/hierarchy-window-population-qualification-v2.json'
ENROLLED = ROOT/'audits/hierarchy-window-population-qualification-enrollment-v2.json'
FAILED = ROOT/'jobs/37-window-population-qualify-shared/receipt.json'
EXPERIMENT = 'UC-B2-H12-qualification-oracle-v2'


def qualify():
    start = time.monotonic(); r = read(REG)
    for b in r['sources']: checked(b)
    parent = study.registry(); assert read(checked(parent['exact_selection_qualification']))['status'] == 'passed'
    failure = read(checked(r['failed_attempt'])); assert failure['status'] == 'failed' and failure['returncode'] == 1
    rng = np.random.default_rng(30103012)
    x = rng.normal(size=(512, 19)).astype(np.float32); q = rng.normal(size=(16, 19)).astype(np.float32)
    ids = np.arange(512, dtype=np.uint32)*17+3; qi = np.arange(16, dtype=np.uint32)+100000
    source = truth.build_truth(q, x[:256], qi, ids[:256], 'cosine')
    fixed = dict(source, reference_ids_sha256=truth.array_sha256(ids.astype(np.int64)),
                 reference_ids_set_sha256=truth.array_sha256(np.sort(ids.astype(np.int64))))
    rm = rng.normal(size=(512, 2)).astype(np.float32); rm[:64] = 0
    qm = np.zeros((16, 2), np.float32); ro = np.arange(512)%16; qo = np.arange(16)
    before = measured_score(qm, rm[:256], qi, ids[:256], source, qo, ro[:256], True)
    after = measured_score(qm, rm, qi, ids, fixed, qo, ro, True)
    dense = metrics.score_exact(qm, rm, qi, ids, fixed, scaled_fractions=(.0001, .001, .01), **eligible(qo, ro, ids))
    for k in ('recall', 'coverage', 'rank_strictly_closer', 'rank_tie_count'):
        assert np.array_equal(after[k], dense[k]), k
    # Independent exhaustive eligible-distance ordering on EVERY query,
    # including zero source coverage. Do not exclude the failing fixture rows.
    oracle = np.full(after['map_top15_reference_positions'].shape, -1, np.int64)
    distances = np.full(oracle.shape, np.inf)
    for i in range(len(qi)):
        pos = np.flatnonzero((ro == qo[i]) & (ids != qi[i]))
        d = np.zeros(len(pos), np.float64)
        for dim in range(qm.shape[1]):
            delta = rm[pos, dim].astype(np.float64)-np.float64(qm[i, dim]); d += delta*delta
        order = np.lexsort((ids[pos], d))[:15]; oracle[i, :len(order)] = pos[order]
        distances[i, :len(order)] = d[order]
    assert np.array_equal(after['map_top15_reference_positions'], oracle)
    assert np.array_equal(after['map_top15_distance_squared'], distances)
    zero = after['coverage'] == 0; assert zero.any()
    assert np.all(dense['map_top15_reference_positions'][zero] == -1)
    assert np.array_equal(dense['map_top15_reference_positions'][~zero], oracle[~zero])
    assert np.array_equal(before['coverage'], after['coverage'])
    assert np.all(after['rank_strictly_closer'] >= before['rank_strictly_closer'])
    assert np.all(after['rank_tie_count'] >= before['rank_tie_count'])
    assert np.all(after['recall'][:, :3] <= before['recall'][:, :3]+1e-12)
    ix = np.array([7, 3, 0, 7]); sub = canonical_subtruth(fixed, ix, qi[ix])
    reordered = measured_score(qm[ix], rm, qi[ix], ids, sub, qo[ix], ro, True)
    assert np.array_equal(reordered['recall'], after['recall'][ix])
    after.update(query_ids=qi, query_families=np.arange(16)); selected = profiles.subset(after, ix)
    for k in ('truth_offsets', 'truth_ids', 'truth_weights', 'recall'): assert np.array_equal(selected[k], reordered[k]), k
    immutable(QUAL, dict(status='passed', registration=bind(REG), scientific_registration=bind(study.REG),
        original_failure=r['failed_attempt'], synthetic_queries=len(qi), zero_coverage_queries=int(zero.sum()),
        legacy_dense_top15_empty_only_at_zero_coverage=True, independent_exhaustive_all_query_top15_positions_and_distances_exact=True,
        recall_coverage_strict_and_tie_rank_oracle_exact=True, fixed_target_coverage_and_rank_monotonicity=True,
        canonical_uint32_subset_and_duplicate_order_exact=True,
        scope='Only the qualification reference for top15 diagnostics changes. Corpus scorer, maps, source truth, roles, budgets and scientific gates remain byte-identical. All fixture rows remain included.',
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    # Explicit bridge for the original immutable downstream dependency. The
    # failed v1 job remains failed; this is evidence from the named v2 check.
    immutable(study.QUAL, dict(status='passed', registration=bind(study.REG), execution_registration=bind(REG),
        qualification=bind(QUAL), original_failed_attempt=r['failed_attempt'],
        disposition='Dependency bridge to separately registered v2 independent-oracle qualification; original v1 execution remains failed and charged.',
        completed_utc=now()))


def register():
    from .scheduler_v3 import admission_lock, alive
    from .capacity_dimension import forecast
    parent = study.registry(); old = read(FAILED)
    assert old['status'] == 'failed' and old['returncode'] == 1 and not study.QUAL.exists()
    log = Path(old['log']); assert 'AssertionError: map_top15_reference_positions' in log.read_text()
    for ds in ('openalex', 'monet'):
        assert not (study.directory(ds)/'prepare.json').exists()
        state = ROOT/'jobs'/('37-window-population-prepare-'+ds)/'state.json'
        if state.exists(): assert not alive(read(state).get('child', {}))
    paths = list(dict.fromkeys([str(__file__), str(precedent.__file__), *[b['path'] for b in parent['sources']]]))
    with admission_lock(ROOT):
        bounds = forecast([dict(seconds=180, threads=2, gpu=False)])
        immutable(REG, dict(status='registered', experiment_id=EXPERIMENT, created_utc=now(), parent=bind(study.REG),
            campaign=bind(ROOT/'operational-contract-v2.json'), sources=[bind(p) for p in paths],
            failed_attempt=bind(FAILED), traceback=bind(log), prior_independent_oracle=bind(precedent.__file__),
            diagnosis='The inherited dense metric reference skips top15 diagnostics when no source target is eligible. The production tree scorer still returns actual eligible map neighbors. This same oracle limitation was previously diagnosed by H1 execution-v2.',
            changed='Keep the identical fixture, every query, all main dense rank/coverage checks and the original production scorer. Verify top15 positions AND distances with a direct per-query eligible-distance stable-ID exhaustive oracle, including zero coverage. Reproduce the legacy missing diagnostic and retain exact duplicate/subset/fixed-target checks.',
            unchanged='No production scoring, coordinate, source arithmetic, role, scientific hypothesis, cost gate or target population changes.',
            qualification_bridge=str(study.QUAL), bridge_policy='Write a named v2 pass and explicit execution-qualified bridge only after all assertions pass. Original failed receipt/source remains immutable; no failed job is relabeled complete.',
            forecast=bounds, stopping='One180second CPU2 qualification attempt,0GPU,0.002GiB. Any discrepancy in the independent production check blocks H12; no automatic retry or fixture omission.'))
        job = spec('37a-window-population-qualification-v2', MODULE+'.window_population_qualification_v2', ['qualify'],
            threads=2, memory=2, seconds=180, disk=.002, outputs=[QUAL, study.QUAL], card='U8', experiment=EXPERIMENT,
            registration=REG, sources=paths, category='diagnostic')
        job['research_phase']='larger_followup'
        enqueue(job, [dict(path=str(FAILED), status='failed'), dict(path=str(ENROLLED), status='complete')])
        immutable(ENROLLED, dict(status='complete', registration=bind(REG), job=job['id'], forecast=bounds, created_utc=now()))
    print(json.dumps(read(REG)['forecast'], indent=2))


if __name__ == '__main__': globals()[sys.argv[1]]()
