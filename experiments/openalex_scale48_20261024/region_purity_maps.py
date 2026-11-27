"""Region agreement for identity-validated public query/reference map pairs."""
from .common import *
from .region_purity_source import BASE, REG
from .region_purity_core import (VOCABULARIES, BUDGET_LABELS, map_agreement,
    squared_distances, agreement, ratio_of_means)
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from .metric_inventory import score_records
from experiments.benchmark_20261019.truth import array_sha256
from scipy.spatial import cKDTree
import numpy as np
import sys
import time


def reference_role(record):
    panel = record['reference_panel']
    if panel in ('ref-heldout', 'heldout-1000000'):
        assert record['reference_count'] == 1000000
        return 'ref_heldout'
    if panel == 'ref-train-4m':
        assert record['reference_count'] == 4000000
        return 'train_4m'
    if panel.startswith('projection-') and record['dataset'] == 'openalex-denseon':
        assert int(panel.split('-')[1]) == record['reference_count']
        return 'proj_8m'
    return None


def sweep():
    assert read(REG)['status'] == 'registered'
    added = []
    retained = skipped = 0
    for rec in score_records():
        role = reference_role(rec)
        if role is None or rec['query_role'] != 'dev_queries':
            skipped += 1
            continue
        identifier = rec['summary']['sha256'][:24]
        rp = ROOT/'registrations/region-purity-maps'/(identifier+'.json')
        if rp.exists():
            assert read(rp)['score'] == rec['summary']
            retained += 1
            continue
        if 'validation' in rec:
            validation = read(rec['validation']['path'])
            assert validation['status'] == 'passed' and not validation['failures']
            qb = [validation['coordinates']['dev_queries']]
        else:
            score = read(rec['summary']['path'])
            assert score['status'] == 'complete' and score['scalar_ranks_and_top15_passed']
            assert not score['sealed_test_opened']
            qb = score['query_coordinates']
        assert rec['query_count'] == 4096 and len(qb) == 1
        for b in qb+rec['reference_coordinates']:
            assert bind(b['path']) == b
        source = BASE/rec['dataset']/role/'complete.json'
        output = ROOT/'reports/region-purity-maps'/(identifier+'.json')
        immutable(rp, dict(status='registered', score=rec['summary'], family=rec['family'],
            dataset=rec['dataset'], model=rec['model'], placement=rec.get('placement'),
            training_support_rows=rec.get('training_support_rows'), reference_fitted_rows=rec.get('reference_fitted_rows'),
            reference_panel=rec['reference_panel'], reference_count=rec['reference_count'],
            reference_role=role, source_agreement=str(source),
            full_query_ids_sha256=rec['query_ids_sha256'], reference_ids_set_sha256=rec['reference_ids_set_sha256'],
            query_coordinates=qb, reference_coordinates=rec['reference_coordinates'],
            score_validation=rec.get('validation'), fit=rec['fit'], output=str(output),
            registration=bind(REG), source=bind(Path(__file__)), registered_utc=now()))
        jid = 'region-purity-map-'+identifier
        job(jid, [PYTHON, '-m', MODULE+'.region_purity_maps', 'run', rp], seconds=600, threads=2,
            memory=6, disk=.005, outputs=[output], dependencies=[source, rp], priority=94)
        validate(read(ROOT/'specs'/(jid+'.job.json')), read(ROOT/'campaign.json'))
        added.append(identifier)
    print(json.dumps(dict(added=len(added), retained=retained, excluded_other_populations=skipped)), flush=True)


def load_coordinates(bindings, count):
    arrays = []
    for b in bindings:
        assert bind(b['path']) == b
        arrays.append(np.load(b['path'], mmap_mode='r'))
    if len(arrays) == 1:
        assert len(arrays[0]) >= count
        value = np.asarray(arrays[0][:count], np.float64)
    else:
        assert sum(len(x) for x in arrays) == count
        value = np.concatenate(arrays).astype(np.float64)
    assert np.isfinite(value).all() and value.shape[1] in (2, 3)
    return value


def finite(value):
    if isinstance(value, np.ndarray):
        return finite(value.tolist())
    if isinstance(value, list):
        return [finite(x) for x in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def family_intervals(map_values, source_values, groups):
    unique, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(728)
    counts = np.bincount(inverse)
    shape = map_values.shape[1:]
    map_sums = np.zeros((len(unique), *shape))
    source_sums = np.zeros_like(map_sums)
    np.add.at(map_sums, inverse, map_values)
    np.add.at(source_sums, inverse, source_values)
    values = []
    for _ in range(2000):
        selected = rng.integers(0, len(unique), len(unique))
        number = counts[selected].sum()
        mp = map_sums[selected].sum(0)/number
        sp = source_sums[selected].sum(0)/number
        ratio = np.divide(mp, sp, out=np.full_like(mp, np.nan), where=sp > 0)
        values.append(np.stack((mp, sp, mp-sp, ratio)))
    draws = np.asarray(values)
    intervals = np.full((2, *draws.shape[1:]), np.nan)
    for index in np.ndindex(draws.shape[1:]):
        column = draws[(slice(None), *index)]
        if np.isfinite(column).all():
            intervals[(slice(None), *index)] = np.quantile(column, [.025, .975])
    return dict(query_family_count=len(unique), family_count_at_least30=len(unique) >= 30,
        labels=['map_agreement', 'source_agreement', 'map_minus_source', 'map_over_source'],
        ci95=finite(intervals), undefined_draws=np.sum(~np.isfinite(draws), axis=0).tolist(),
        resamples=2000, seed=728)


def run(registration):
    start = time.monotonic()
    rp = Path(registration)
    r = read(rp)
    assert r['status'] == 'registered' and r['registration'] == bind(REG)
    assert r['source'] == bind(Path(__file__))
    assert bind(r['score']['path']) == r['score']
    sp = Path(r['source_agreement'])
    s = read(sp)
    assert s['status'] == 'complete' and s['registration'] == bind(REG)
    assert s['dataset'] == r['dataset'] and s['role'] == r['reference_role']
    n = r['reference_count']
    panel = next(p for p in s['panels'] if p['reference_count'] == n)
    assert panel['full_component_witnesses_passed']
    assert s['reference_ids_set_sha256'][str(n)] == r['reference_ids_set_sha256']
    arrays = {}
    for key in ['labels', 'query_labels', 'query_positions']:
        b = s[key]
        assert bind(b['path']) == b
        arrays[key] = np.load(b['path'], mmap_mode='r')
    assert bind(panel['source_agreement']['path']) == panel['source_agreement']
    source_values = np.load(panel['source_agreement']['path'])
    mdp = ROOT/'registrations/public-dev-metadata-v1.json'
    md = read(mdp)['datasets'][r['dataset']]
    assert md['manifest'] == s['role_manifest']
    for key in ['query_ids', 'groups']:
        assert bind(md[key]['path']) == md[key]
    qids = np.asarray(np.load(md['query_ids']['path']), np.int64)
    assert array_sha256(qids) == r['full_query_ids_sha256']
    selected = arrays['query_positions']
    assert array_sha256(qids[selected]) == s['query_ids_sha256']
    groups = np.load(md['groups']['path'])[selected]
    labels = arrays['labels'][:n]
    qlabels = arrays['query_labels']
    query = load_coordinates(r['query_coordinates'], len(qids))[selected]
    xy = load_coordinates(r['reference_coordinates'], n)
    assert query.shape[1] == xy.shape[1]
    tree = cKDTree(xy)
    result = np.empty_like(source_values)
    candidate_counts = []
    for i in range(len(query)):
        result[i], count = map_agreement(query[i], xy, labels, qlabels[i], panel['budgets'], tree)
        candidate_counts.append(count)
    witnesses = [0, len(query)//2, len(query)-1]
    for i in witnesses:
        direct = squared_distances(query[i], xy)
        oracle = agreement(direct, labels, qlabels[i], panel['budgets'])
        np.testing.assert_allclose(result[i], oracle, rtol=0, atol=2e-15)
    for i in reversed(witnesses):
        replay, _ = map_agreement(query[i], xy, labels, qlabels[i], panel['budgets'], tree)
        np.testing.assert_array_equal(result[i], replay)
    numerator, denominator, ratio = ratio_of_means(result, source_values)
    out = Path(r['output'])
    assert not out.exists()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out.with_suffix('.per_query.npy'), result)
    write(out, dict(status='complete', registration=bind(rp), metric_registration=bind(REG),
        dataset=r['dataset'], model=r['model'], placement=r['placement'], family=r['family'],
        training_support_rows=r['training_support_rows'], reference_fitted_rows=r['reference_fitted_rows'],
        score=r['score'], fit=r['fit'], reference_count=n, dimension=xy.shape[1],
        query_count=len(query), query_positions=s['query_positions'], query_ids_sha256=s['query_ids_sha256'],
        source_agreement=bind(sp), source_panel=panel['source_agreement'],
        query_coordinates=r['query_coordinates'], reference_coordinates=r['reference_coordinates'],
        vocabularies=list(VOCABULARIES), budget_labels=list(BUDGET_LABELS), requested_budgets=panel['budgets'],
        map_mean_agreement=finite(numerator), source_mean_agreement=finite(denominator),
        map_over_source=finite(ratio), map_minus_source=finite(numerator-denominator),
        per_query_map_agreement=bind(out.with_suffix('.per_query.npy')),
        paired_family_uncertainty=family_intervals(result, source_values, groups),
        full_map_component_witnesses=witnesses, full_map_component_witnesses_passed=True,
        independent_query_replay=True, candidate_count_quantiles=np.quantile(candidate_counts, [0, .5, 1]).tolist(),
        interpretation='Descriptive fixed-codebook region agreement on 128 shared public queries. Ratio of means, not mean per-query ratios. Ratios above one can indicate excess separation. Conditional family intervals do not cover label-model uncertainty or adaptive method selection.',
        protected_roles_opened=False, source=bind(Path(__file__)), elapsed_seconds=time.monotonic()-start,
        completed_utc=now()))
    print('REGION MAP', r['model'], r['reference_panel'], finite(ratio), flush=True)


if __name__ == '__main__':
    {'sweep': sweep, 'run': run}[sys.argv[1]](*sys.argv[2:])
