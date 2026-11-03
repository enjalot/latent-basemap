"""R17 conditional 4M transfer of its four existing proposal families.

No new proposals are generated. The original 1M query gate selects budgets;
every selected budget is evaluated at 4M, without another proxy filter.
"""
from .common import *
from . import diffusion_window_probe as original_probe
from . import diffusion_window_evaluation as original_evaluation
from . import flow_window_evaluation_4m as evaluator
from .portfolio_probe import combine
from .adaptive_reference_core import allocate
from .mst_window_probe import root_replay
from .window_extension_scale4m import select
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import ast
import inspect
import sys
import time

QUAL = ROOT/'reports/round17-union-transfer-qualification-v1.json'
ADMIT = ROOT/'registrations/round17-union-transfer-admission-v1.json'
SOURCE_REG = ROOT/'registrations/round17-union-window-portfolio-4m-v1.json'
PROBE = ROOT/'reports/round17-union-window-probe-4m-v1.json'
EVAL = ROOT/'registrations/round17-union-4m-window-evaluation-v1.json'
OUT = ROOT/'reports/round17-union-4m-window-query-gate-v1.json'


def union_records(families, n, arms, quantum, prior, minimum):
    """The extended branch of R17's registered source allocation."""
    assert set(families) == {'metis', 'pagerank', 'triangle', 'flow'}
    witnesses = root_replay(families)
    old = combine({k: families[k] for k in ['metis', 'pagerank']})
    extended = combine(families)
    original = sum(r['population']**2 for r in families['metis'])/n
    results = []
    for arm, budget in arms.items():
        old_decision = allocate(old, n, budget, quantum)
        assert old_decision == next(r for r in prior['arms'] if r['arm'] == arm)['portfolio']
        decision = allocate(extended, n, budget, quantum)
        assert decision['loading_reduction'] >= old_decision['loading_reduction']
        loading = original-decision['loading_reduction']
        baseline_loading = original-old_decision['loading_reduction']
        selected = []
        for r, choice in zip(extended, decision['choices']):
            option = r['options'][choice]
            selected.append(dict(parent=r['parent'], family=option['family'], original_option=option['original_option']))
        gain = 1-loading/baseline_loading
        results.append(dict(mode='extended', arm=arm, budget=budget, portfolio=decision,
            baseline_portfolio=old_decision, selected=selected,
            original_reference_weighted_loading=original,
            baseline_reference_weighted_loading=baseline_loading,
            portfolio_reference_weighted_loading=loading,
            additional_relative_loading_reduction=gain,
            relative_loading_reduction_vs_original_R7=1-loading/(original-old_decision['loading_reduction']),
            proxy_admission_passed=budget > 0 and gain >= minimum))
    return results, witnesses


def adapted(name):
    tree = ast.parse(inspect.getsource(getattr(evaluator, name)))
    replacements = []; bindings = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            old = node.value
            new = old.replace('round13-flow-4m', 'round17-union-4m').replace('r13-flow-4m', 'r17-union-4m')
            new = new.replace('.flow_window_evaluation_4m', '.union_window_transfer')
            if new == '-flow-': new = '-r17-'
            if new.startswith('R13'): new = new.replace('R13', 'R17 union', 1)
            if new != old:
                replacements.append(dict(before=old, after=new)); node.value = new
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'bindings':
            assert name == 'materialize'
            assert ast.unparse(node.value) == "dict(reg['baseline_statistics'], **{selection['mode']: probe['statistics'][selection['mode']]})"
            node.value = ast.parse("dict(reg['baseline_statistics'])", mode='eval').body
            bindings += 1
    assert bindings == (1 if name == 'materialize' else 0)
    namespace = dict(evaluator.__dict__, SOURCE_REG=SOURCE_REG, PROBE=PROBE,
        EVAL=EVAL, OUT=OUT, __file__=__file__, comparison=comparison)
    exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), namespace)
    return namespace[name], dict(literal_replacements=replacements, family_binding_assignments=bindings)


def comparison(tag, control, candidates):
    return adapted('comparison')[0](tag, control, candidates)


def validate_adapter():
    q = read(QUAL)
    assert q['status'] == 'passed' and q['source'] == bind(Path(__file__))
    for b in q['bound_sources']: assert bind(b['path']) == b


def qualify():
    reg = read(original_probe.REG); prior = read(reg['original_portfolio_probe']['path'])
    families = {k: read(b['path'])['records'] for k, b in reg['existing_statistics'].items()}
    for b in [reg['original_portfolio_probe'], *reg['existing_statistics'].values()]: assert bind(b['path']) == b
    rows, witnesses = union_records(families, 1000000, reg['arms'], reg['loss_quantum'], prior,
        reg['source_admission_minimum_relative_loading_reduction'])
    expected = [r for r in read(original_probe.OUT)['records'] if r['mode'] == 'extended']
    assert rows == expected
    proofs = {name: adapted(name)[1] for name in ['stage', 'comparison', 'materialize', 'readout']}
    source = dict(reference_count=1000000, modes=['extended'], arms=dict(b0005=.0005, b0010=.001))
    evaluation = dict(selections={f'extended-{a}': dict(mode='extended', source_arm=a) for a in source['arms']},
        arms={f'extended-{a}': v for a, v in source['arms'].items()})
    gate = dict(status='complete', records=[dict(arm=f'extended-{a}', four_million_transfer_gate=a == 'b0010') for a in source['arms']])
    assert select(source, evaluation, gate) == {'b0010': .001}
    assert select(source, evaluation, dict(gate, records=[])) == {}
    bad = dict(evaluation, arms=dict(evaluation['arms'], **{'extended-b0010': .002}))
    try: select(source, bad, gate)
    except AssertionError: pass
    else: raise AssertionError('Changed loss budget accepted')
    assert evaluator.PANEL == 'projection-4000000'
    assert 'proxy_admission_passed' not in inspect.getsource(evaluator.stage)
    assert "reg['selected_from_1m_only']" in inspect.getsource(evaluator.materialize)
    immutable(QUAL, dict(status='passed', source=bind(Path(__file__)),
        bound_sources=[bind(m.__file__) for m in [original_probe, original_evaluation, evaluator]] +
            [bind(Path(__file__).with_name(n+'.py')) for n in ['portfolio_probe', 'adaptive_reference_core',
                'mst_window_probe', 'window_extension_scale4m', 'portfolio_materialize', 'adaptive_reference_finish',
                'reference_queries', 'reference_geometry', 'reference_score_v2', 'reference_comparison', 'tile_retrieval']],
        source_replay=bind(original_probe.OUT), source_replay_arms=[r['arm'] for r in rows],
        all_three_source_allocations_and_selections_replayed_exactly=True,
        root_witnesses=witnesses, adapter_proofs=proofs,
        selection_changed_budget_rejected=True, empty_gate_closes_without_4m_work=True,
        four_million_source_gain_is_not_an_admission_filter=True,
        numerical_policy='Reuse the qualified four-family union, allocator and 4M evaluator; only family-binding collection and path/name literals change.',
        completed_utc=now()))
    print('R17 union transfer qualified; all 1M source decisions replay exactly.')


def admit():
    validate_adapter()
    baseline = ROOT/'registrations/round07-source-portfolio-4m-v1.json'; base = read(baseline)
    statistics = dict(base['statistics']); evidence = [bind(baseline), bind(base['output'])]
    for stem, family, number in [('motif', 'triangle', 10), ('flow', 'flow', 13)]:
        p = ROOT/'reports'/f'round{number:02d}-{stem}-window-probe-4m-v1.json'
        d = read(p); assert d['status'] == 'complete' and not d['query_truth_read'] and not d['query_coordinates_read']
        statistics[family] = d['statistics'][family]; evidence.append(bind(p))
    for b in statistics.values():
        assert bind(b['path']) == b
        d = read(b['path']); assert d['parent_fit'] == base['parent']
        assert d['reference_only_proposals_and_selection'] and not d['query_coordinates_read_by_proposals']
        assert [r['parent'] for r in d['records']] == list(range(512))
        assert sum(r['population'] for r in d['records']) == 4000000
    immutable(ADMIT, dict(status='admitted_pending_1m_query_gate', source=bind(Path(__file__)), qualification=bind(QUAL),
        original_registration=bind(original_probe.REG), original_evaluation=bind(original_evaluation.EVAL),
        original_query_gate=str(original_evaluation.OUT), query_gate_exists_at_admission=original_evaluation.OUT.exists(),
        baseline_registration=bind(baseline), baseline_probe=bind(base['output']),
        statistics=statistics, evidence=evidence, parent=base['parent'],
        policy=read(original_probe.REG)['transfer'], no_new_source_proposals=True,
        protected_roles_opened=False, registered_utc=now()))
    identifier = 'r17-union-4m-transfer-admission'
    job(identifier, [PYTHON, '-m', MODULE+'.union_window_transfer', 'stage4m'],
        seconds=180, threads=1, memory=2, disk=.02, outputs=[SOURCE_REG],
        dependencies=[ADMIT, QUAL, original_evaluation.OUT], priority=33)
    validate(read(ROOT/'specs'/(identifier+'.job.json')), read(ROOT/'campaign.json'))
    print('Conditional R17 union 4M transfer waits for its original 1M query gate.')


def stage4m():
    validate_adapter(); admission = read(ADMIT)
    assert admission['source'] == bind(Path(__file__)) and admission['qualification'] == bind(QUAL)
    for key in ['original_registration', 'original_evaluation', 'baseline_registration', 'baseline_probe', 'parent']:
        b = admission[key]; assert bind(b['path']) == b
    old = read(original_probe.REG); evaluation = read(original_evaluation.EVAL); gate = read(original_evaluation.OUT)
    assert gate['registration'] == bind(original_evaluation.EVAL)
    assert gate['original_registration'] == bind(original_probe.REG) and gate['source_screen'] == bind(original_probe.OUT)
    selected = select(old, evaluation, gate)
    assert all(evaluation['selections'][r['arm']]['mode'] == 'extended' for r in gate['records'] if r['four_million_transfer_gate'])
    if not selected:
        immutable(SOURCE_REG, dict(status='closed_no_1m_query_arms', arms={}, advancement_evidence=bind(original_evaluation.OUT),
            pre_admission=bind(ADMIT), source=bind(Path(__file__)), completed_utc=now()))
        immutable(OUT, dict(status='complete', records=[], no_1m_query_arms_passed=True, no_4m_runs=True,
            advancement_evidence=bind(original_evaluation.OUT), pre_admission=bind(ADMIT), completed_utc=now()))
        return
    base = read(admission['baseline_registration']['path'])
    assert base['reference_count'] == 4000000
    assert all(base['arms'][a] == b for a, b in selected.items())
    inherited = original_evaluation.aliased_read(original_probe.REG)
    reg = {key: inherited[key] for key in ['seed', 'split_rule', 'loss_quantum', 'query_methods',
        'source_admission_minimum_relative_loading_reduction', 'query_transfer_gate']}
    immutable(SOURCE_REG, dict(reg, status='registered', reference_count=4000000, parent=admission['parent'],
        arms=selected, modes=['extended'], baseline_registration=admission['baseline_registration'],
        baseline_statistics=admission['statistics'], original_portfolio_probe=admission['baseline_probe'],
        source=bind(Path(__file__)), adapter_qualification=bind(QUAL), pre_admission=bind(ADMIT),
        selected_from_1m_only=True, advancement_evidence=bind(original_evaluation.OUT),
        predecessor=bind(original_probe.REG), source_evaluation=bind(original_evaluation.EVAL),
        scaling_condition='4M fitted projection references under fixed 2M support and nested512 roots; 1M selection uses heldout references. This is not an actual-support or nested-population scaling law.',
        registered_utc=now()))
    job('r17-union-4m-source-probe', [PYTHON, '-m', MODULE+'.union_window_transfer', 'probe'], fit=True,
        seconds=300, threads=1, memory=4, disk=.05, outputs=[PROBE], dependencies=[SOURCE_REG, QUAL, ADMIT], priority=38)
    job('r17-union-4m-stage-evaluation', [PYTHON, '-m', MODULE+'.union_window_transfer', 'stage'],
        seconds=120, threads=1, memory=2, disk=.02, outputs=[EVAL], dependencies=[PROBE, ADMIT], priority=30)
    for name in ['r17-union-4m-source-probe', 'r17-union-4m-stage-evaluation']:
        validate(read(ROOT/'specs'/(name+'.job.json')), read(ROOT/'campaign.json'))
    print('R17 union 4M budgets admitted:', selected)


def probe():
    validate_adapter(); start = time.monotonic(); reg = read(SOURCE_REG)
    assert reg['source'] == bind(Path(__file__)) and reg['selected_from_1m_only']
    families = {}
    for family, b in reg['baseline_statistics'].items():
        assert bind(b['path']) == b
        d = read(b['path']); assert d['parent_fit'] == reg['parent']
        assert d['reference_only_proposals_and_selection'] and not d['query_coordinates_read_by_proposals']
        families[family] = d['records']
    b = reg['original_portfolio_probe']; assert bind(b['path']) == b
    rows, witnesses = union_records(families, 4000000, reg['arms'], reg['loss_quantum'], read(b['path']),
        reg['source_admission_minimum_relative_loading_reduction'])
    immutable(PROBE, dict(status='complete', registration=bind(SOURCE_REG), qualification=bind(QUAL),
        statistics=reg['baseline_statistics'], records=rows, all_owner_roots_replayed_bitwise=witnesses,
        query_coordinates_read=False, query_truth_read=False, no_new_candidate_optimization=True,
        original_R7_allocations_replayed_bitwise=True, every_selected_1m_policy_retained=True,
        source=bind(Path(__file__)), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('R17 4M source allocations retained:', [(r['arm'], r['additional_relative_loading_reduction']) for r in rows])


def stage(): validate_adapter(); adapted('stage')[0]()
def materialize(arm): validate_adapter(); adapted('materialize')[0](arm)
def readout(): validate_adapter(); adapted('readout')[0]()


if __name__ == '__main__':
    {'qualify': qualify, 'admit': admit, 'stage4m': stage4m, 'probe': probe,
        'stage': stage, 'materialize': materialize, 'readout': readout}[sys.argv[1]](*sys.argv[2:])
