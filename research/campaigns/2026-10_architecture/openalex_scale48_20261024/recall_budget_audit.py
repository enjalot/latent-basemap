"""Secondary candidate-budget diagnostics on already admitted public ranks."""
from .common import *
from . import recall_budget_core as core
from .qualify_recall_budget import QUAL
from .stage_benchmarks import job
import numpy as np
import sys


REG = ROOT/'registrations/recall-budget-audit-v1.json'
BASE = ROOT/'reports/recall-budgets'
KEYS = ['truth_offsets', 'truth_weights', 'rank_strictly_closer', 'rank_tie_count',
        'eligible_reference_count', 'full_reference_count_after_self_exclusion',
        'requested_budget', 'recall', 'coverage']
LABELS = ['family', 'dataset', 'model', 'placement', 'query_role', 'reference_panel',
          'reference_count', 'training_support_rows', 'reference_fitted_rows',
          'query_ids_sha256', 'reference_ids_set_sha256']


def validate():
    q = read(QUAL)
    assert q['status'] == 'passed' and q['core'] == bind(core.__file__)
    for key in ['inherited_rank_function', 'exact_scorer']:
        assert bind(q[key]['path']) == q[key]
    if REG.exists():
        r = read(REG)
        assert r['source'] == bind(Path(__file__)) and r['qualification'] == bind(QUAL)


def stage():
    validate()
    immutable(REG, dict(status='registered', source=bind(Path(__file__)), core=bind(core.__file__),
        qualification=bind(QUAL), targets=core.TARGETS, recall_comparison_tolerance=core.TOLERANCE,
        query_quantiles=core.QUANTILES,
        definition='For each query and target, the smallest integer map-candidate budget whose fractional-tie source-top15 recall is at least the target within the fixed1e-12 arithmetic tolerance. Search the complete eligible range. A target above source-neighbor coverage is unreachable and receives a -1 sentinel, never the tile size or zero.',
        fractions='Divide each attained budget by that query\'s full reference count after stable-ID self exclusion. A tile restriction does not change the denominator. This is an exact budget fraction, not an inverse rounded FFR request.',
        summaries='Report attainability and nearest-rank5th/50th/90th/95th percentiles over all queries, placing unreachable targets after every finite budget. A percentile beyond the attained count is unavailable. Also retain explicitly conditional attained-only quantiles. No infinity interpolation or dropped failures.',
        scope='Exploratory descriptive diagnostic registered after earlier quality outcomes. The six primary retrieval budgets and all admission gates remain unchanged. Candidate count is not a source-lookup, nearest-neighbor search, tile-loading or latency measurement.',
        input_policy='Only public scores in the qualified v5 metric inventory, their matched tile-restricted scores, and the12 frozen R16 public-development refinement conditions. Each input freezes its own score binding and audited axis labels before inversion. Future scores enter through the same unchanged sweep.',
        arithmetic='Reuse the qualified saved-rank recall function and verify every original budget before binary search; verify attained budgets and their immediate predecessors afterward.',
        protected_roles_opened=False, no_new_fitting=True, registered_utc=now()))
    sweep()


def inputs():
    pointer = read(ROOT/'reports/metric-inventory-v5-latest.json')
    ip = Path(pointer['inventory']['path']); assert bind(ip) == pointer['inventory']
    inventory = read(ip); rows = []
    for r in inventory['scores']:
        assert r['query_role'] in ['dev_queries', 'train_512k']
        rows.append(dict(score=r['summary'], view='global',
            labels={key: r.get(key) for key in LABELS}, admission_evidence=bind(ip)))
    from .negative_window_refinement import REG as R16
    from .negative_window_evaluation import OUT as R16_SCORES
    r16 = read(R16)
    for c in r16['conditions']:
        p = R16_SCORES/str(c['rows'])/c['arm']/'summary.json'
        if not p.exists(): continue
        s = read(p); i = s['identity']
        assert s['status'] == 'complete' and i['query_role'] == 'dev_queries'
        assert i['condition'] == 'restarted_umap_window_diagnostic'
        assert not s['sealed_test_opened'] and not s['all_evaluated_queries_fitted']
        rows.append(dict(score=bind(p), view='global', admission_evidence=bind(R16), labels=dict(
            family='negative_window_refinement', dataset=i['dataset'], model=i['model'],
            placement=i['placement'], query_role=i['query_role'], reference_panel=i['reference_panel'],
            reference_count=s['reference_count'], training_support_rows=c['rows'], reference_fitted_rows=None,
            query_ids_sha256=i['query_ids_sha256'], reference_ids_set_sha256=i['reference_ids_set_sha256'])))
    by_score = {r['score']['path']: r for r in rows}
    assert len(by_score) == len(rows)
    for p in sorted((ROOT/'tile-scores').glob('**/summary.json')):
        s = read(p); b = s['global_score']
        if b['path'] not in by_score: continue
        parent = by_score[b['path']]; assert b == parent['score'] and s['status'] == 'complete'
        rows.append(dict(score=bind(p), view='tile', labels=parent['labels'],
            admission_evidence=parent['admission_evidence'], global_score=b))
    return rows


def sweep():
    validate(); assert REG.exists(); added = retained = 0
    for row in inputs():
        key = hashlib.sha256(row['score']['path'].encode()).hexdigest()[:24]
        rp = ROOT/'registrations/recall-budgets'/(key+'.json')
        out = BASE/key/'summary.json'
        if rp.exists():
            old = read(rp)
            assert old['input']['score'] == row['score'] and old['input']['view'] == row['view']
            assert old['input']['labels'] == row['labels'] and old['registration'] == bind(REG)
            retained += 1; continue
        immutable(rp, dict(status='registered', input=row, output=str(out), registration=bind(REG),
            source=bind(Path(__file__)), registered_utc=now()))
        job('recall-budget-'+key, [PYTHON, '-m', MODULE+'.recall_budget_audit', 'run', rp],
            seconds=120, threads=1, memory=2, disk=.002, outputs=[out],
            dependencies=[rp, REG, QUAL, row['score']['path']], priority=95)
        added += 1
    print('Recall-budget audit:', added, 'new,', retained, 'retained public score inputs', flush=True)


def run(path):
    validate(); rp = Path(path); reg = read(rp); row = reg['input']
    assert reg['registration'] == bind(REG) and reg['source'] == bind(Path(__file__))
    p = Path(row['score']['path']); assert bind(p) == row['score']; score = read(p)
    assert row['labels']['query_role'] in ['dev_queries', 'train_512k']
    if row['view'] == 'tile': assert score['global_score'] == row['global_score']
    arrays = {}
    for key in KEYS:
        b = score['arrays'][key]; assert bind(b['path']) == b
        arrays[key] = np.load(b['path'])
    replay = core.recall_at(arrays, arrays['requested_budget'])
    np.testing.assert_allclose(replay, arrays['recall'], rtol=0, atol=2e-15)
    result = core.inverse(arrays); descriptions = core.describe(result)
    out = Path(reg['output']); out.parent.mkdir(parents=True)
    saved = {}
    for key in ['budgets', 'fractions', 'attainable']:
        ap = out.parent/(key+'.npy'); assert not ap.exists(); np.save(ap, result[key]); saved[key] = bind(ap)
    immutable(out, dict(status='complete', input_registration=bind(rp), registration=bind(REG),
        input=row, targets=core.TARGETS, descriptions=descriptions, arrays=saved,
        original_budget_replay=True, query_count=len(result['coverage']),
        source_coverage_mean=float(result['coverage'].mean()), iterations=result['iterations'],
        minimal_budget_and_predecessor_verified=True, source=bind(Path(__file__)),
        no_protected_roles_opened=True, completed_utc=now()))
    print('Inverse recall budgets complete', row['view'], row['labels']['model'], flush=True)


if __name__ == '__main__':
    {'stage': stage, 'sweep': sweep, 'run': run}[sys.argv[1]](*sys.argv[2:])
