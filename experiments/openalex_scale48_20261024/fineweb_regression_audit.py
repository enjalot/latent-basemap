"""Post-outcome recipe and fitted-query audit; no refitting or selection."""
from .common import *
from .stage_benchmarks import job
from .baseline_catalog import load_arrays, minimal
from .metric_profiles import recall_at
from experiments.benchmark_20261019.truth import array_sha256
from experiments.benchmark_20261019 import metrics
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
import io
import numpy as np
import sys


REG = ROOT/'registrations/fineweb-u2d-regression-audit-v1.json'
OUT = ROOT/'reports/fineweb-u2d-regression-audit-v1.json'


def npy_sha(a):
    stream = io.BytesIO(); np.save(stream, a, allow_pickle=False)
    return hashlib.sha256(stream.getvalue()).hexdigest()


def run():
    reg = read(REG); records = []; fitted = []; truth_previous = None
    for c in reg['conditions']:
        for key in ['fit', 'review', 'projection', 'fitted_heldout_score']:
            assert bind(c[key]['path']) == c[key]
        f = read(c['fit']['path']); review = read(c['review']['path'])
        assert f['status'] == 'complete' and review['status'] == 'passed' and not review['failures']
        assert review['fit_receipt'] == c['fit']
        s = read(f['config_path']); pr = read(c['projection']['path'])
        assert pr['fit_receipt_sha256'] == c['fit']['sha256']
        assert pr['saved_train_coordinates']['unchanged_after_insertion']
        assert pr['insertion_batch_permutation_qualification']['passed']
        graph = read(s['graph_receipt_path'])
        assert sha(s['graph_receipt_path']) == f['graph_receipt_sha256']
        insertion = pr['projection_roles']['dev_queries']['projection']
        search = read(insertion['search_receipt_path'])
        assert sha(insertion['search_receipt_path']) == insertion['search_receipt_sha256']
        p = Path(c['fitted_heldout_score']['path']); score = read(p); a, ab = load_arrays(p, score)
        qb = minimal(f['coordinates']['train']); rb = minimal(pr['projection_roles']['ref_heldout'])
        for b in [qb, rb]: assert bind(b['path']) == b
        q = np.load(qb['path'], mmap_mode='r')[:4096]
        r = np.load(rb['path'], mmap_mode='r')
        qi = np.asarray(np.load(s['roles']['train']['ids'], mmap_mode='r')[:4096], np.int64)
        ri = np.asarray(np.load(s['roles']['ref_heldout']['ids'], mmap_mode='r'), np.int64)
        assert q.shape == (4096, 2) and r.shape == (1000000, 2)
        if c['training_rows'] < 4000000:
            u = score['identity']['config']['user']
            assert u['query_role'] == 'fitted_train_prefix4096'
            assert u['fit_receipt_sha256'] == c['fit']['sha256']
            assert u['coordinate_sha256'] == dict(query=npy_sha(np.asarray(q)), reference=rb['sha256'])
            assert score['identity']['query_identity'] == array_sha256(qi)
            tp = Path(score['truth_dir'])/'truth.json'
            assert score['identity']['truth_artifact_sha256'][str(tp)] == sha(tp)
            expected = [score['score']['budgets'][str(label)]['mean_recall'] for label in a['budget_labels']]
        else:
            assert score['status'] == 'complete' and score['scalar_ranks_and_top15_passed']
            assert score['query_coordinates'] == qb and score['reference_coordinates'] == [rb]
            assert score['identity']['fit'] == c['fit']
            assert score['identity']['query_ids_sha256'] == array_sha256(qi)
            tp = Path(score['identity']['truth']['path']); assert bind(tp) == score['identity']['truth']
            expected = score['global_recall']
        tm, truth = _load_truth_panel(tp.parent)
        assert tm['query_ids_sha256'] == array_sha256(qi)
        assert tm['reference_ids_set_sha256'] == array_sha256(np.sort(ri))
        for key in ['ids', 'offsets', 'weights']:
            np.testing.assert_array_equal(a['truth_'+key], truth[key])
            if truth_previous is not None: np.testing.assert_array_equal(truth[key], truth_previous[key])
        if records:
            np.testing.assert_array_equal(qi, previous_qi); np.testing.assert_array_equal(ri, previous_ri)
        previous_qi, previous_ri, truth_previous = qi, ri, truth
        np.testing.assert_array_equal(a['requested_budget'], np.broadcast_to([15,250,2000,100,1000,10000], (4096,6)))
        np.testing.assert_array_equal(a['requested_budget'], a['actual_budget'])
        assert (a['coverage'] == 1).all() and (a['full_reference_count_after_self_exclusion'] == 1000000).all()
        replay = recall_at(a, a['requested_budget'])
        np.testing.assert_allclose(replay, a['recall'], rtol=0, atol=2e-15)
        np.testing.assert_allclose(replay.mean(axis=0), expected, rtol=0, atol=1e-14)
        order = np.argsort(ri, kind='stable'); witnesses = []
        for row in [0, 2047, 4095]:
            d = metrics._map_distance(q[row], r); first, last = truth['offsets'][row:row+2]
            positions = order[np.searchsorted(ri[order], truth['ids'][first:last])]
            for ix, pos in enumerate(positions):
                assert int((d < d[pos]).sum()) == a['rank_strictly_closer'][first+ix]
                assert int((d == d[pos]).sum()) == a['rank_tie_count'][first+ix]
            cutoff = np.partition(d, 14)[14]; take = np.flatnonzero(d <= cutoff)
            take = take[np.lexsort((ri[take], d[take]))][:15]
            np.testing.assert_array_equal(ri[take], a['map_top15_reference_ids'][row]); witnesses.append(row)
        ignore = ['search_receipt_path','search_receipt_sha256','neighbor_ids_sha256','cosine_similarities_sha256']
        settings = {k:v for k,v in insertion.items() if k not in ignore}
        fitted.append(replay)
        records.append(dict(training_rows=c['training_rows'], fit=c['fit'], fit_review=c['review'], projection=c['projection'],
            parameters=f['parameters'], umap_source_identity=f['umap_source_identity'], insertion_settings=settings,
            graph_backend=graph['cuVS'], graph_canary=graph['exact_sample_audit'],
            source_search_canaries=search['exact_sample_audit'], graph=bind(s['graph_receipt_path']),
            source_search=bind(insertion['search_receipt_path']),
            fitted_heldout_score=c['fitted_heldout_score'], fitted_means=replay.mean(axis=0).tolist(),
            fitted_zero_fraction=(replay == 0).mean(axis=0).tolist(), array_bindings=ab,
            fitted_source_excess_mean=float(a['top15_source_distance_excess'].mean()),
            full_reference_scalar_witnesses=witnesses, all_query_arithmetic_replayed=True,
            nominal_layout_epochs=200, nominal_edge_epochs=int(f['fit_state']['nnz'])*200))
    for key in ['parameters', 'umap_source_identity', 'insertion_settings', 'graph_backend']:
        assert all(x[key] == records[0][key] for x in records)
    source = Path(records[0]['umap_source_identity']['package']).parent/'umap_.py'
    assert sha(source) == records[0]['umap_source_identity']['umap_module_sha256']
    code = source.read_text()
    assert 'if graph.shape[0] <= 10000:\n        default_epochs = 500\n    else:\n        default_epochs = 200' in code
    assert all(x['parameters']['n_epochs'] is None for x in records)
    dev = ROOT/'reports/benchmark-support-scaling/jina-fineweb-en-U2-d.json'
    comparison = read(dev); assert comparison['status'] == 'complete'
    immutable(OUT, dict(status='passed', registration=bind(REG), records=records,
        recipe_and_source_identical_across_scales=True, fitted_query_and_reference_identities_identical=True,
        fitted_source_truth_identical=True, fitted_four_million_minus_two_million=(fitted[-1]-fitted[-2]).mean(axis=0).tolist(),
        dev_comparison=bind(dev), protected_roles_opened=False, completed_utc=now(), source=bind(Path(__file__)),
        interpretation='Post-outcome audit, not a new experiment. The decline also appears for fitted query coordinates against identical heldout references, and is not confined to unseen-query insertion. Both heldout references and public dev queries still use frozen insertion. Graph/search canaries are sampled, not exhaustive all-row guarantees. Matching settings do not establish a universal scale effect; one fit seed per scale, changed support and total compute, and spectral initialization variability remain. Fitted-query differences are descriptive; no independent-generalization or identity-family interval claim.'))
    print(json.dumps(dict(status='passed', fitted_means=[x['fitted_means'] for x in records], output=str(OUT))))


def stage():
    catalog = read(ROOT/'registrations/benchmark-density-catalog-v1.json'); conditions = []
    for c in catalog['conditions']:
        if c['dataset'] != 'jina-fineweb-en' or c['method'] != 'U2-d': continue
        n = c['training_rows']
        if n == 524288: p = BENCH/'scores-rowwise-v2/jina-fineweb-en/512k/U2-d/fitted_train_prefix4096/ref_heldout_1000000/summary.json'
        elif n == 2000000: p = BENCH/'scores-rowwise-v3/jina-fineweb-en/2m/U2-d-v3/fitted_train_prefix4096/ref_heldout_1000000/summary.json'
        else: p = ROOT/'benchmark-scores/jina-fineweb-en/U2-d/train_512k/ref-heldout/summary.json'
        conditions.append(dict(training_rows=n, **{k:bind(c[k]) for k in ['fit','review','projection']}, fitted_heldout_score=bind(p)))
    assert [x['training_rows'] for x in conditions] == [524288,2000000,4000000]
    immutable(REG, dict(status='registered', conditions=conditions, exploratory_post_outcome=True,
        scope='Recipe equality, sampled search quality and independently replayed fixed-heldout fitted-query diagnostics. No numerical protected-role access or new fits.',
        source=bind(Path(__file__)), registered_utc=now()))
    job('fineweb-u2d-regression-audit-v1', [PYTHON,'-m',MODULE+'.fineweb_regression_audit','run'],
        seconds=300, threads=1, memory=4, disk=.01, outputs=[OUT], dependencies=[REG], priority=28)


if __name__ == '__main__': {'stage':stage, 'run':run}[sys.argv[1]]()
