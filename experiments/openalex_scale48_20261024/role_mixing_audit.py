"""Public Fineweb fitted/inferred role composition, conditioned on source neighbors."""
from .common import *
from .baseline_catalog import minimal, load_arrays
from .fineweb_regression_audit import npy_sha
from .global_structure_core import family_summary
from .metric_profiles import recall_at
from .role_mixing_core import map_share, cutoff_share, measurements
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from experiments.benchmark_20261019.truth_roles import _role_arrays
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
from experiments.benchmark_20261019.truth import array_sha256
from experiments.benchmark_20261019.metrics import _map_distance, _validate_truth
from scipy.spatial import cKDTree
import numpy as np
import sys


REG = ROOT/'registrations/fineweb-role-mixing-audit-v1.json'
DIRECTORY = ROOT/'reports/role-mixing'
COLUMNS = ['source_fitted_share', 'map_fitted_share', 'map_minus_source_share',
           'absolute_share_error', 'source_fractional_inverse_simpson',
           'map_fractional_inverse_simpson', 'inverse_simpson_difference']


def register():
    catalog = ROOT/'registrations/benchmark-density-catalog-v1.json'
    rows = [c for c in read(catalog)['conditions'] if c['dataset'] == 'jina-fineweb-en']
    assert len(rows) == 9
    assert {(c['method'], c['training_rows']) for c in rows} == {
        (method, n) for method in ['N2', 'U2-d', 'U2-n60'] for n in [524288, 2000000, 4000000]}
    pairs = []
    keys = {(c['method'], c['training_rows']): c['key'] for c in rows}
    for method in ['N2', 'U2-d', 'U2-n60']:
        for a, b in [(524288, 2000000), (2000000, 4000000)]:
            pairs.append(dict(control=keys[method, a], candidate=keys[method, b], kind='support_size'))
    for n in [524288, 2000000, 4000000]:
        for method in ['U2-d', 'U2-n60']:
            pairs.append(dict(control=keys['N2', n], candidate=keys[method, n], kind='method'))
    deps = [Path(__file__).with_name(name) for name in [
        'role_mixing_core.py', 'global_structure_core.py', 'baseline_catalog.py',
        'metric_profiles.py', 'fineweb_regression_audit.py']]
    deps += [REPO/'experiments/benchmark_20261019'/name for name in [
        'truth_roles.py', 'density_curve_score_v4.py', 'metrics.py']]
    qualification = ROOT/'reports/role-mixing-core-qualification-v1.json'
    q = read(qualification)
    assert q['status'] == 'passed' and q['core'] == bind(deps[0])
    immutable(REG, dict(status='registered', conditions=rows, paired_comparisons=pairs,
        catalog=bind(catalog), qualification=bind(qualification), producer=bind(Path(__file__)),
        dependencies=[bind(p) for p in deps], columns=COLUMNS, k=15,
        query_role='dev_queries', query_count=4096, reference_panel='train plus twice as many projection rows',
        scope='Post-outcome diagnostic selected after the Fineweb U2-d regression. All three canonical methods and all three scales are included, including pending 4M fits. No new fits or selection gate.',
        definitions='Source fitted share is exact source-top15 fractional mass on training IDs divided by 15. Map fitted share uses all reference points, ordered FP64 map distances and fractional cutoff ties. Primary diagnostics are signed map-minus-source share and absolute share error. Nominal fitted proportion is 1/3; the source neighborhood is the target, not a global uniform-mixing null. Inverse Simpson is computed from the fractional composition, not averaged over random tie selections.',
        inspiration=dict(title='A test metric for assessing single-cell RNA-seq batch correction',
            doi='https://doi.org/10.1038/s41592-018-0254-1',
            adaptation='Neighborhood label-mixing diagnostic inspired by kBET. This is neither its chi-square rejection test nor an exact LISI implementation; fit/inference roles replace batch labels and matched source neighbors replace the global label distribution.'),
        uncertainty='Paired public-development identity-family bootstrap, 2000 draws. Conditional on these source universes and fitted geometries; not fit-seed, source-reference-sampling or post-selection uncertainty. Larger diversity alone is not better.',
        metadata=bind(ROOT/'registrations/public-dev-metadata-v1.json'),
        protected_roles_opened=False, source_vectors_read=False, registered_utc=now()))
    print('REGISTERED 9 role-composition conditions and 12 paired contrasts')


def projection_path(c):
    amendments = read(ROOT/'registrations/benchmark-density-projection-bindings-v1.json')['projections']
    return amendments.get(c['key'], {}).get('path', c['projection'])


def coordinate_bindings(c):
    f = read(c['fit']); review = read(c['review'])
    assert f['status'] == 'complete' and review['status'] == 'passed' and not review['failures']
    assert review['fit_receipt'] == bind(c['fit'])
    if c['method'].startswith('N'):
        return {a:minimal(f['inference_roles'][a]['coordinates']) for a in ['train', 'projection', 'dev_queries']}
    p = projection_path(c)
    if p:
        projection = read(p)
        assert projection['status'] == 'complete' and projection['fit_receipt_sha256'] == sha(c['fit'])
        assert projection['saved_train_coordinates']['unchanged_after_insertion']
        assert projection['insertion_batch_permutation_qualification']['passed']
        roles = projection['projection_roles']
    else:
        assert f['insertion_batch_permutation_qualification']['passed']
        roles = f['projection_roles']
    return dict(train=minimal(f['coordinates']['train']), **{a:minimal(roles[a]) for a in ['projection', 'dev_queries']})


def sweep():
    reg = read(REG); assert reg['producer'] == bind(Path(__file__))
    historical = read(ROOT/'registrations/public-baseline-heldout-catalog-v1.json')['conditions']
    added = retained = waiting = 0
    for c in reg['conditions']:
        rp = ROOT/'registrations/role-mixing'/(c['key']+'.json')
        if rp.exists(): retained += 1; continue
        prerequisites = [c['fit'], c['review']]
        projection = projection_path(c)
        if projection: prerequisites.append(projection)
        review_path = ROOT/'reports/benchmark-score-reviews/jina-fineweb-en'/(c['method']+'.json')
        if not c['inherited']: prerequisites.append(review_path)
        if not all(Path(p).exists() for p in prerequisites): waiting += 1; continue
        coordinates = coordinate_bindings(c)
        for b in coordinates.values(): assert bind(b['path']) == b
        if c['inherited']:
            h = next(x for x in historical if x['key'] == c['key'])
            assert h['fit'] == c['fit'] and h['coordinate_bindings']['dev_queries'] == coordinates['dev_queries']
            union_sha = npy_sha(np.concatenate([np.load(coordinates[a]['path'], mmap_mode='r') for a in ['train', 'projection']]))
            choices = []
            for sp in Path(h['score']['path']).parent.parent.glob('*/summary.json'):
                if not ('3x' in sp.parent.name or 'union' in sp.parent.name): continue
                score = read(sp); u = score['identity']['config']['user']
                if u.get('method') == c['method'] and u.get('fit_receipt_sha256') == sha(c['fit']) and u.get('coordinate_sha256') == dict(query=coordinates['dev_queries']['sha256'], reference=union_sha):
                    choices.append(sp)
            assert len(choices) == 1, (c['key'], choices)
            sp = choices[0]; score_review = None
        else:
            sp = ROOT/'benchmark-scores/jina-fineweb-en'/c['method']/'dev_queries/3x-train-4m/summary.json'
            r = read(review_path); assert r['status'] == 'passed' and not r['failures']
            assert sum(x['summary'] == bind(sp) for x in r['panels']) == 1
            score_review = bind(review_path)
        output = DIRECTORY/(c['key']+'.json')
        immutable(rp, dict(status='registered', roster=bind(REG), condition=c,
            fit=bind(c['fit']), fit_review=bind(c['review']), projection=bind(projection) if projection else None,
            coordinates=coordinates, score=bind(sp), score_review=score_review,
            output=str(output), producer=bind(Path(__file__)), registered_utc=now()))
        identifier = 'role-mixing-'+c['key']+'-v1'
        job(identifier, [PYTHON, '-m', MODULE+'.role_mixing_audit', 'run', rp],
            seconds=600, threads=2, memory=6, disk=.01, outputs=[output], dependencies=[rp], priority=45)
        validate(read(ROOT/'specs'/(identifier+'.job.json')), read(ROOT/'campaign.json')); added += 1
    for i, pair in enumerate(reg['paired_comparisons']):
        ap, bp = [DIRECTORY/(pair[key]+'.json') for key in ['control', 'candidate']]
        identifier = f'role-mixing-paired-{i:02d}-v1'
        if (ROOT/'specs'/(identifier+'.job.json')).exists(): continue
        if not all((ROOT/'registrations/role-mixing'/(pair[key]+'.json')).exists() for key in ['control','candidate']): continue
        output = DIRECTORY/f'paired-{i:02d}.json'
        job(identifier, [PYTHON, '-m', MODULE+'.role_mixing_audit', 'compare', str(i)],
            seconds=120, threads=1, memory=2, disk=.002, outputs=[output], dependencies=[REG, ap, bp], priority=96)
        validate(read(ROOT/'specs'/(identifier+'.job.json')), read(ROOT/'campaign.json'))
    print(json.dumps(dict(added=added, retained=retained, waiting=waiting)))


def checked(path):
    r = read(path); reg = read(REG)
    assert r['roster'] == bind(REG) and r['producer'] == reg['producer'] == bind(Path(__file__))
    for b in reg['dependencies'] + [reg['qualification'], reg['metadata']]: assert bind(b['path']) == b
    for key in ['fit', 'fit_review', 'projection', 'score', 'score_review']:
        if r[key] is not None: assert bind(r[key]['path']) == r[key]
    for b in r['coordinates'].values(): assert bind(b['path']) == b
    return r, reg


def run(path):
    r, reg = checked(path); c = r['condition']; n = c['training_rows']
    assert coordinate_bindings(c) == r['coordinates']
    mp = Path(c['manifest']['path']); assert bind(mp) == c['manifest']; m = read(mp)
    f = read(c['fit']); source = f['binding']['source_store_identity'] if c['method'].startswith('N') else f['role_contract']
    assert source['role_manifest_sha256'] == c['manifest']['sha256']
    role_names = {524288:('train_512k','proj_1m'), 2000000:('train_2m','proj_4m'), 4000000:('train_4m','proj_8m')}[n]
    ids = {}; role_bindings = {}
    for alias, role in zip(['train','projection','dev_queries'], [*role_names,'dev_queries']):
        _, value, row_path, id_path = _role_arrays(mp, m, role)
        assert sha(row_path) == source['role_store_rows_file_sha256'][alias]
        assert sha(id_path) == source['role_id_file_sha256'][alias]
        ident = f['inference_roles'][alias] if c['method'].startswith('N') else f['role_identity'][alias]
        assert Path(ident['ids_path']) == id_path
        assert ident['ids_sha256' if c['method'].startswith('N') else 'ordered_ids_sha256'] == sha(id_path)
        ids[alias] = np.asarray(value, np.int64)
        role_bindings[alias] = dict(role=role, rows=bind(row_path), ids=bind(id_path))
    qi = ids['dev_queries']; ri = np.concatenate([ids['train'], ids['projection']])
    assert len(ids['train']) == n and len(ids['projection']) == 2*n and len(qi) == 4096
    sorted_ri = np.sort(ri); assert np.all(sorted_ri[1:] > sorted_ri[:-1])
    assert not np.isin(qi, sorted_ri, assume_unique=True).any()
    xy32 = np.concatenate([np.load(r['coordinates'][a]['path'], mmap_mode='r') for a in ['train', 'projection']])
    q = np.load(r['coordinates']['dev_queries']['path'])
    assert xy32.shape == (3*n, 2) and q.shape == (4096, 2) and xy32.dtype == q.dtype == np.float32
    assert np.isfinite(xy32).all() and np.isfinite(q).all()
    sp = Path(r['score']['path']); score = read(sp); arrays, ab = load_arrays(sp, score)
    qhash, rhash = array_sha256(qi), array_sha256(sorted_ri)
    if c['inherited']:
        ident = score['identity']; u = ident['config']['user']
        assert u['method'] == c['method'] and u['fit_receipt_sha256'] == r['fit']['sha256']
        assert u['query_role'] == 'dev_queries' and u['coordinate_sha256'] == dict(query=r['coordinates']['dev_queries']['sha256'], reference=npy_sha(xy32))
        assert ident['query_identity'] == qhash and ident['map_rank_identity']['reference_ids_set_sha256'] == rhash
        tp = Path(score['truth_dir'])/'truth.json'; assert ident['truth_artifact_sha256'][str(tp)] == sha(tp)
        expected = [score['score']['budgets'][str(label)]['mean_recall'] for label in arrays['budget_labels']]
    else:
        assert score['status'] == 'complete' and score['scalar_ranks_and_top15_passed'] and score['global_eligibility']
        assert not score['sealed_test_opened'] and score['identity']['fit'] == r['fit']
        assert score['query_coordinates'] == r['coordinates']['dev_queries']
        assert score['reference_coordinates'] == [r['coordinates'][a] for a in ['train', 'projection']]
        assert score['identity']['query_ids_sha256'] == qhash and score['identity']['reference_ids_set_sha256'] == rhash
        assert score['identity']['reference_component_roles'] == list(role_names)
        tp = Path(score['identity']['truth']['path']); assert bind(tp) == score['identity']['truth']
        expected = score['global_recall']
    tm, truth = _load_truth_panel(tp.parent)
    offsets, source_ids, weights = _validate_truth(dict(truth, **{k:tm[k] for k in ['query_ids_sha256','reference_ids_set_sha256']}), qi, ri)
    positions = np.searchsorted(sorted_ri, source_ids)
    assert (positions < len(ri)).all() and np.array_equal(sorted_ri[positions], source_ids)
    assert not (source_ids == np.repeat(qi, np.diff(offsets))).any()
    for key in ['ids','offsets','weights']: np.testing.assert_array_equal(arrays['truth_'+key], truth[key])
    assert (arrays['coverage'] == 1).all() and (arrays['full_reference_count_after_self_exclusion'] == 3*n).all()
    budget = [15, 250, 2000] + [int(np.floor(3*n*v+.5)) for v in [.0001,.001,.01]]
    np.testing.assert_array_equal(arrays['requested_budget'], np.broadcast_to(budget, (4096,6)))
    np.testing.assert_array_equal(arrays['actual_budget'], arrays['requested_budget'])
    replay = recall_at(arrays, arrays['requested_budget'])
    np.testing.assert_allclose(replay, arrays['recall'], rtol=0, atol=2e-15)
    np.testing.assert_allclose(replay.mean(0), expected, rtol=0, atol=1e-14)
    train_ids = np.sort(ids['train']); pos = np.searchsorted(train_ids, source_ids)
    in_train = train_ids[np.minimum(pos, n-1)] == source_ids
    rows = np.repeat(np.arange(4096), np.diff(offsets))
    source_share = np.bincount(rows, weights=weights*in_train, minlength=4096)/15
    xy = xy32.astype(np.float64); del xy32
    labels = np.arange(3*n) < n; tree = cKDTree(xy)
    map_values = np.empty(4096); details = []
    for row, query in enumerate(q):
        map_values[row], detail = map_share(query, xy, labels, tree); details.append(detail)
    witnesses = []
    for row in [0,2047,4095]:
        oracle, detail = cutoff_share(_map_distance(q[row], xy), labels)
        assert oracle == map_values[row]
        assert all(detail[key] == details[row][key] for key in detail)
        witnesses.append(dict(query_row=row, exhaustive_share=oracle, **detail))
    values = measurements(source_share, map_values)
    md = read(reg['metadata']['path'])['datasets'][c['dataset']]
    assert md['query_identity'] == qhash and bind(md['groups']['path']) == md['groups']
    groups = np.load(md['groups']['path']); summary = family_summary(values, groups)
    out = Path(r['output']); out.parent.mkdir(parents=True, exist_ok=True)
    arr = out.with_suffix('.per-query.npy'); assert not arr.exists(); np.save(arr, values, allow_pickle=False)
    tie_path = out.with_suffix('.cutoffs.npz'); assert not tie_path.exists()
    np.savez(tie_path, **{k:np.asarray([v[k] for v in details]) for k in details[0]})
    immutable(out, dict(status='complete', registration=bind(path), condition=c, columns=COLUMNS,
        per_query=bind(arr), cutoff_arrays=bind(tie_path), family_summary=summary,
        query_identity=qhash, reference_identity=rhash, query_count=4096, reference_count=3*n,
        nominal_fitted_share=1/3, roles=role_bindings, score=r['score'], fit=r['fit'], source_truth=bind(tp),
        score_arrays=ab, coordinates=r['coordinates'], all_six_budget_arithmetic_replayed=True,
        full_reference_scalar_witnesses=witnesses, map_candidate_count_quantiles=np.quantile([v['candidates'] for v in details],[0,.5,.99,1]).tolist(),
        map_cutoff_tie_count_quantiles=np.quantile([v['tied'] for v in details],[0,.5,.99,1]).tolist(),
        uncertainty=reg['uncertainty'], protected_roles_opened=False, source_vectors_read=False,
        producer=bind(Path(__file__)), completed_utc=now()))
    print(json.dumps(dict(key=c['key'], means=summary['mean'], output=str(out))))


def compare(index):
    reg = read(REG); assert reg['producer'] == bind(Path(__file__))
    pair = reg['paired_comparisons'][int(index)]
    ap, bp = [DIRECTORY/(pair[key]+'.json') for key in ['control','candidate']]
    a, b = read(ap), read(bp)
    assert a['status'] == b['status'] == 'complete' and a['query_identity'] == b['query_identity']
    assert a['columns'] == b['columns'] == COLUMNS
    for s in [a,b]: assert bind(s['per_query']['path']) == s['per_query']
    x, y = [np.load(s['per_query']['path']) for s in [a,b]]
    if pair['kind'] == 'method':
        assert a['reference_identity'] == b['reference_identity']
        for key in ['truth_ids','truth_offsets','truth_weights']:
            bindings = [s['score_arrays'][key] for s in [a,b]]
            for binding in bindings: assert bind(binding['path']) == binding
            np.testing.assert_array_equal(*[np.load(binding['path']) for binding in bindings])
        np.testing.assert_array_equal(x[:,0], y[:,0])
    md = read(reg['metadata']['path'])['datasets']['jina-fineweb-en']
    assert bind(md['groups']['path']) == md['groups'] and md['query_identity'] == a['query_identity']
    summary = family_summary(y-x, np.load(md['groups']['path']))
    np.testing.assert_allclose(summary['mean'], y.mean(0)-x.mean(0), rtol=0, atol=2e-13)
    immutable(DIRECTORY/f'paired-{int(index):02d}.json', dict(status='complete', registration=bind(REG),
        pair=pair, control=bind(ap), candidate=bind(bp), columns=COLUMNS, paired_difference=summary,
        uncertainty=reg['uncertainty'], source_universes_change_with_support=pair['kind']=='support_size',
        protected_roles_opened=False, producer=bind(Path(__file__)), completed_utc=now()))


if __name__ == '__main__': {'register':register, 'sweep':sweep, 'run':run, 'compare':compare}[sys.argv[1]](*sys.argv[2:])
