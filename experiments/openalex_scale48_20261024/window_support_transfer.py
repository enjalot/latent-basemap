"""Conditional transfer of R13/R17 windows to matched actual support sizes.

The existing 4M-reference query gates select budgets. New support cases retain
those budgets without another source-proxy filter. Numerical proposal workers,
allocation, materialization, independent predictors and metrics are inherited.
"""
from .common import *
from . import flow_window_probe_4m as flow
from . import motif_window_probe_4m as triangle
from . import flow_window_evaluation_4m as evaluator
from . import union_window_transfer as union
from . import support_reference_evaluation as matched
from . import support_reference_admission_v2 as queries
from .support_reference_transfer import paths as matched_paths, METHODS
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from .portfolio_probe import combine
from .adaptive_reference_core import allocate
from .mst_window_probe import root_replay
import ast
import inspect
import multiprocessing as mp
import numpy as np
import sys
import time


REG = ROOT/'registrations/window-actual-support-transfer-v1.json'
QUAL = ROOT/'reports/window-actual-support-transfer-qualification-v1.json'
BASE = ROOT/'data/window-actual-support-transfer'
MODES = ['flow', 'extended']
MEASURES = ['querygeometry_source15_r1', 'querylines8_s2']
SOURCES = {'flow': (flow.REG, evaluator.EVAL, evaluator.OUT),
           'extended': (union.SOURCE_REG, union.EVAL, union.OUT)}


def context(mode, support):
    support = int(support); assert mode in MODES and support in [2, 4]
    c = matched_paths(support, 4000000)
    tag = f'window-{mode}-support{support}m-reference4m-direct512'
    folder = BASE/tag
    return dict(c=c, tag=tag, folder=folder, support=support, mode=mode,
        source=folder/'source-registration.json', probe=folder/'probe.json',
        evaluation=folder/'evaluation.json', staged=folder/'staged.json')


def select(source, evaluation, gate, mode):
    assert gate['status'] == 'complete' and source['reference_count'] == 4000000
    selected = {}
    for row in gate['records']:
        if not row['four_million_replication_gate']: continue
        item = evaluation['selections'][row['arm']]
        assert item['mode'] == mode
        arm = item['source_arm']; budget = evaluation['arms'][row['arm']]
        assert arm in ['b0005', 'b0010'] and source['arms'][arm] == matched.ARMS[arm] == budget
        assert arm not in selected; selected[arm] = budget
    return selected


def decisions(families, n, arms, quantum, prior, minimum, mode):
    if mode == 'extended':
        return union.union_records(families, n, arms, quantum, prior, minimum)
    assert mode == 'flow' and set(families) == {'metis', 'pagerank', 'flow'}
    witnesses = root_replay(families)
    baseline = combine({k: families[k] for k in ['metis', 'pagerank']})
    merged = combine(families)
    original = sum(r['population']**2 for r in families['flow'])/n
    rows = []
    for arm, budget in arms.items():
        previous = allocate(baseline, n, budget, quantum)
        assert previous == next(r for r in prior['arms'] if r['arm'] == arm)['portfolio']
        decision = allocate(merged, n, budget, quantum)
        assert decision['loading_reduction'] >= previous['loading_reduction']
        loading = original-decision['loading_reduction']; base_loading = original-previous['loading_reduction']
        chosen = []
        for record, choice in zip(merged, decision['choices']):
            option = record['options'][choice]
            chosen.append(dict(parent=record['parent'], family=option['family'], original_option=option['original_option']))
        gain = 1-loading/base_loading
        rows.append(dict(mode=mode, arm=arm, budget=budget, portfolio=decision,
            baseline_portfolio=previous, selected=chosen, original_reference_weighted_loading=original,
            baseline_reference_weighted_loading=base_loading, portfolio_reference_weighted_loading=loading,
            additional_relative_loading_reduction=gain, proxy_admission_passed=budget > 0 and gain >= minimum))
    return rows, witnesses


def adapted_materialize(c):
    tree = ast.parse(inspect.getsource(evaluator.materialize)); changed_flag = 0; changed_bindings = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == 'selected_from_1m_only':
            node.value = 'selected_from_4m_query_only'; changed_flag += 1
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'bindings':
            assert ast.unparse(node.value) == "dict(reg['baseline_statistics'], **{selection['mode']: probe['statistics'][selection['mode']]})"
            node.value = ast.parse("dict(reg['baseline_statistics'], **probe['statistics'])", mode='eval').body
            changed_bindings += 1
    assert (changed_flag, changed_bindings) == (1, 1)
    namespace = dict(evaluator.__dict__, EVAL=c['evaluation'], PROBE=c['probe'], __file__=__file__)
    exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), namespace)
    return namespace['materialize'], dict(admission_flag_replacements=changed_flag, family_binding_replacements=changed_bindings)


def score(name, method):
    return ROOT/'scores'/name/method/evaluator.PANEL/'summary.json'


def tile(name, method):
    return ROOT/'tile-scores'/name/method/evaluator.PANEL/'summary.json'


def report_prefix(c, method):
    assert method in MEASURES
    return c['tag']+'-'+method


def adapted_readout(c, method):
    prefix = report_prefix(c, method)
    tree = ast.parse(inspect.getsource(evaluator.readout)); replacements = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and 'round13-flow-4m-' in node.value:
            node.value = node.value.replace('round13-flow-4m-', prefix+'-'); replacements += 1
    assert replacements == 2
    output = ROOT/'reports'/(prefix+'-gate-v1.json')
    def annotated_write(path, value):
        value = dict(value, actual_source_support_rows=c['support']*1000000,
            fitted_reference_count=4000000, root_hierarchy_recipe='direct512METIS',
            query_method=method, support_transfer_registration=bind(REG),
            gate_role='Original geometry predictor replication' if method == MEASURES[0] else 'Matched two-sweep predictor replication')
        immutable(path, value)
    namespace = dict(evaluator.__dict__, EVAL=c['evaluation'], SOURCE_REG=c['source'], PROBE=c['probe'],
        OUT=output, __file__=__file__, tile=lambda name: tile(name, method), immutable=annotated_write)
    exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), namespace)
    return namespace['readout'], dict(comparison_path_replacements=replacements, output=str(output))


def validate():
    q = read(QUAL); r = read(REG)
    assert q['status'] == 'passed' and q['source'] == r['source'] == bind(Path(__file__))
    assert r['qualification'] == bind(QUAL)
    for b in q['bound_sources'] + q['inherited_qualifications']: assert bind(b['path']) == b


def worker(args):
    family, registration, graph, contract = args
    original = {'flow': flow, 'triangle': triangle}[family]
    function = injected(original.worker, REG=Path(registration))
    assert function.__code__ is original.worker.__code__
    return function((graph, contract))


def family_paths(support, family):
    assert family in ['flow', 'triangle']
    folder = BASE/f'support{int(support)}m-reference4m-{family}'
    return folder/'registration.json', folder/'complete.json'


def proposals(support, family):
    validate(); support = int(support); start = time.monotonic()
    rp, output = family_paths(support, family); reg = read(rp)
    assert reg['transfer_registration'] == bind(REG) and bind(reg['parent']['path']) == reg['parent']
    fit = read(reg['parent']['path']); p = read(fit['partition']['path'])
    assert fit['reference_count'] == fit['fitted_rows'] == 4000000 and p['source_support_rows'] == support*1000000
    assert not fit['query_interactions'] and fit['query_rows_in_affinities'] == fit['query_rows_in_repulsion'] == 0
    for b in [fit['coordinates'], fit['partition'], reg['graph']]: assert bind(b['path']) == b
    graph = read(reg['graph']['path']); assert graph['partition'] == fit['partition']
    cp = Path(reg['work'])/'contract.json'
    immutable(cp, dict(registration=bind(rp), parent=reg['parent'], qualification=bind(QUAL), source=bind(Path(__file__))))
    records = []
    with mp.get_context('spawn').Pool(4) as pool:
        for item in pool.imap_unordered(worker, [(family, str(rp), b, bind(cp)) for b in graph['files']], chunksize=1):
            records.append(item)
            if len(records) % 64 == 0: print('SUPPORT WINDOW', support, family, len(records), flush=True)
    records.sort(key=lambda r:r['parent'])
    assert [r['parent'] for r in records] == list(range(512)) and sum(r['population'] for r in records) == 4000000
    immutable(output, dict(status='complete', parent_fit=reg['parent'], records=records, contract=bind(cp),
        reference_only_proposals_and_selection=True, query_coordinates_read_by_proposals=False,
        query_rows_in_partition_fit=0, actual_source_support_rows=support*1000000,
        qualification=bind(QUAL), source=bind(Path(__file__)), elapsed_seconds=time.monotonic()-start, completed_utc=now()))


def admission_path(mode):
    return BASE/(mode+'-admission.json')


def admit(mode):
    validate(); assert mode in MODES
    source_path, evaluation_path, gate_path = SOURCES[mode]; gate = read(gate_path)
    assert gate['status'] == 'complete'
    if not gate['records']:
        assert mode == 'extended' and gate['no_4m_runs']
        selected = {}
    else:
        assert gate['registration'] == bind(evaluation_path) and gate['original_registration'] == bind(source_path)
        evaluation = read(evaluation_path); source = read(source_path)
        assert gate['source_screen'] == evaluation['probe']
        selected = select(source, evaluation, gate, mode)
    immutable(admission_path(mode), dict(status='complete', mode=mode, selected_arms=selected,
        advancement_evidence=bind(gate_path), no_transfer_when_empty=True, source_proxy_not_used_for_new_support_selection=True,
        registration=bind(REG), source=bind(Path(__file__)), completed_utc=now()))
    for support in [2, 4]:
        c = context(mode, support)
        if not selected:
            immutable(c['staged'], dict(status='closed_no_4m_query_arms', arms={}, admission=bind(admission_path(mode)), completed_utc=now()))
            continue
        baseline_reg, _, baseline_probe = matched.family_paths(c['c'])
        job(c['tag']+'-prepare', [PYTHON, '-m', MODULE+'.window_support_transfer', 'prepare', mode, support],
            seconds=180, threads=1, memory=2, disk=.02, outputs=[c['source']],
            dependencies=[admission_path(mode), baseline_reg, baseline_probe], priority=34)
    print('ACTUAL SUPPORT ADMISSION', mode, selected, flush=True)


def prepare(mode, support):
    validate(); c = context(mode, support); admission = read(admission_path(mode)); arms = admission['selected_arms']
    assert arms and admission['registration'] == bind(REG)
    source_path, _, _ = SOURCES[mode]; old = read(source_path)
    baseline_reg, _, baseline_probe = matched.family_paths(c['c']); baseline = read(baseline_reg)
    parent = ROOT/'fits'/c['c']['occupancy']/'fit.json'; fit = read(parent); p = read(fit['partition']['path'])
    assert baseline['parent'] == bind(parent) and p['source_support_rows'] == c['support']*1000000
    assert fit['reference_count'] == 4000000 and fit['source_graph'] == bind(c['c']['graph'])
    families = ['flow'] if mode == 'flow' else ['flow', 'triangle']; outputs = {}
    for family in families:
        rp, output = family_paths(c['support'], family); original = {'flow': flow, 'triangle': triangle}[family]
        # A proposal family is shared if both conditional modes are admitted.
        if not rp.exists():
            inherited = read(original.REG)
            immutable(rp, dict(parent=bind(parent), graph=fit['source_graph'], reference_count=4000000,
                source_support_rows=c['support']*1000000, seed=inherited['seed'], split_rule=inherited['split_rule'],
                work=str(output.parent/'owners'), workers=4, family=family, original_recipe=bind(original.REG),
                transfer_registration=bind(REG), qualification=bind(QUAL), registered_utc=now()))
        r = read(rp)
        assert r['parent'] == bind(parent) and r['graph'] == fit['source_graph'] and r['transfer_registration'] == bind(REG)
        job(f'window-support{c["support"]}m-reference4m-{family}-proposals',
            [PYTHON, '-m', MODULE+'.window_support_transfer', 'proposals', c['support'], family],
            fit=True, seconds=600, threads=4, memory=8, disk=.6, outputs=[output], dependencies=[rp, QUAL], priority=54)
        outputs[family] = str(output)
    inherited = {k: old[k] for k in ['seed', 'split_rule', 'loss_quantum', 'query_transfer_gate', 'source_admission_minimum_relative_loading_reduction']}
    immutable(c['source'], dict(inherited, status='registered', reference_count=4000000,
        source_support_rows=c['support']*1000000, parent=bind(parent), arms=arms, modes=[mode], query_methods=METHODS,
        baseline_registration=bind(baseline_reg), baseline_statistics=baseline['statistics'], baseline_probe=bind(baseline_probe),
        new_statistics=outputs, selected_from_4m_query_only=True, admission=bind(admission_path(mode)),
        transfer_registration=bind(REG), source=bind(Path(__file__)), registered_utc=now()))
    job(c['tag']+'-probe', [PYTHON, '-m', MODULE+'.window_support_transfer', 'probe', mode, c['support']],
        fit=True, seconds=300, threads=1, memory=4, disk=.03, outputs=[c['probe']],
        dependencies=[c['source'], *outputs.values()], priority=54)
    job(c['tag']+'-stage', [PYTHON, '-m', MODULE+'.window_support_transfer', 'stage_case', mode, c['support']],
        seconds=180, threads=1, memory=2, disk=.02, outputs=[c['evaluation'], c['staged']], dependencies=[c['probe']], priority=34)


def probe(mode, support):
    validate(); c = context(mode, support); reg = read(c['source']); families = {}; statistics = {}
    for family, value in {**reg['baseline_statistics'], **reg['new_statistics']}.items():
        b = bind(value) if isinstance(value, str) else value
        assert bind(b['path']) == b; data = read(b['path'])
        assert data['parent_fit'] == reg['parent'] and data['reference_only_proposals_and_selection']
        assert not data['query_coordinates_read_by_proposals']
        families[family] = data['records']
        if family in reg['new_statistics']: statistics[family] = b
    rows, witnesses = decisions(families, 4000000, reg['arms'], reg['loss_quantum'],
        read(reg['baseline_probe']['path']), reg['source_admission_minimum_relative_loading_reduction'], mode)
    immutable(c['probe'], dict(status='complete', registration=bind(c['source']), statistics=statistics,
        records=rows, all_owner_roots_replayed_bitwise=witnesses, query_coordinates_read=False, query_truth_read=False,
        source_proxy_not_used_for_transfer_selection=True, source=bind(Path(__file__)), completed_utc=now()))


def comparison(c, method, tag, control, candidates):
    prefix = report_prefix(c, method); rp = ROOT/'registrations'/(prefix+'-'+tag+'-v1.json')
    out = ROOT/'reports'/rp.name
    immutable(rp, dict(control=str(score(control, method)), candidates={a:str(score(n, method)) for a,n in candidates.items()},
        output=str(out), parent_registration=bind(c['evaluation'])))
    job(prefix+'-'+tag, [PYTHON, '-m', MODULE+'.reference_comparison', rp], seconds=300,
        threads=2, memory=6, disk=.01, outputs=[out],
        dependencies=[score(control, method), *[score(n, method) for n in candidates.values()]], priority=35)
    return out


def stage_case(mode, support):
    validate(); c = context(mode, support); reg = read(c['source']); source = read(c['probe'])
    assert source['registration'] == bind(c['source']) and {r['arm'] for r in source['records']} == set(reg['arms'])
    parent = read(reg['parent']['path'])['name']; baseline = read(reg['baseline_registration']['path'])
    names = {r['mode']+'-'+r['arm']:parent+'-transfer-'+mode+'-'+r['arm']+'-d2' for r in source['records']}
    immutable(c['evaluation'], dict(reg, status='registered', names=names,
        arms={r['mode']+'-'+r['arm']:r['budget'] for r in source['records']},
        selections={r['mode']+'-'+r['arm']:dict(mode=mode, source_arm=r['arm']) for r in source['records']},
        portfolio_names={r['mode']+'-'+r['arm']:baseline['names'][r['arm']] for r in source['records']},
        probe=bind(c['probe']), source_registration=bind(c['source']), qualification=bind(evaluator.ARM_QUAL),
        materializer_core=bind(Path(__file__).with_name('portfolio_materialize.py')),
        finish_core=bind(Path(__file__).with_name('adaptive_reference_finish.py')),
        producer=bind(Path(__file__)), registered_utc=now()))
    for arm, name in names.items():
        prefix = c['tag']+'-'+arm; draft = ROOT/'data/adaptive-reference-drafts'/name/'draft.json'
        fit = ROOT/'fits'/name/'fit.json'
        job(prefix+'-materialize', [PYTHON, '-m', MODULE+'.window_support_transfer', 'materialize', mode, c['support'], arm],
            fit=True, seconds=300, threads=1, memory=6, disk=.3, outputs=[draft], dependencies=[c['evaluation'], QUAL], priority=54)
        job(prefix+'-finish', [PYTHON, '-m', MODULE+'.adaptive_reference_finish', c['evaluation'], arm], gpu=True,
            seconds=600, threads=4, memory=32, disk=.15, outputs=[fit], dependencies=[draft], priority=59)
        output = ROOT/'reports/support-reference-query-admissions'/(name+'.json')
        job(prefix+'-stage-queries', [PYTHON, '-m', MODULE+'.support_reference_admission_v2', 'run', name],
            seconds=180, threads=1, memory=2, disk=.02, outputs=[output], dependencies=[fit, REG, QUAL], priority=34)
    for method in MEASURES:
        deps = [tile(parent, method)]
        for arm, name in names.items():
            control = baseline['names'][read(c['evaluation'])['selections'][arm]['source_arm']]
            deps += [tile(name, method), tile(control, method), comparison(c, method, 'vs-portfolio-'+arm, control, {arm:name})]
        deps.append(comparison(c, method, 'parent-comparison', parent, names))
        output = adapted_readout(c, method)[1]['output']
        job(report_prefix(c, method)+'-readout', [PYTHON, '-m', MODULE+'.window_support_transfer', 'readout', mode, c['support'], method],
            seconds=300, threads=2, memory=6, disk=.02, outputs=[output], dependencies=deps, priority=36)
    immutable(c['staged'], dict(status='complete', evaluation=bind(c['evaluation']), names=names,
        no_source_proxy_reselection=True, query_methods=METHODS, completed_utc=now()))


def materialize(mode, support, arm):
    validate(); adapted_materialize(context(mode, support))[0](arm)


def readout(mode, support, method):
    validate(); adapted_readout(context(mode, support), method)[0]()


def qualify():
    reg = read(flow.REG); probe = read(flow.OUT)
    families = {k:read(b['path'])['records'] for k,b in {**reg['baseline_statistics'], **probe['statistics']}.items()}
    replay, witnesses = decisions(families, 4000000, reg['arms'], reg['loss_quantum'],
        read(reg['baseline_probe']['path']), reg['source_admission_minimum_relative_loading_reduction'], 'flow')
    assert replay == probe['records']
    assert read(union.QUAL)['status'] == 'passed'
    selection = dict(reference_count=4000000, arms=matched.ARMS)
    evaluation = dict(arms={'flow-b0010': .001}, selections={'flow-b0010':dict(mode='flow', source_arm='b0010')})
    gate = dict(status='complete', records=[dict(arm='flow-b0010', four_million_replication_gate=True)])
    assert select(selection, evaluation, gate, 'flow') == {'b0010':.001}
    assert select(selection, evaluation, dict(gate, records=[]), 'flow') == {}
    bad = dict(evaluation, arms={'flow-b0010':.002})
    try: select(selection, bad, gate, 'flow')
    except AssertionError: pass
    else: raise AssertionError('Changed loss budget accepted')
    proofs = []
    for mode in MODES:
        for support in [2,4]:
            c = context(mode, support)
            proofs.append(dict(case=c['tag'], materializer=adapted_materialize(c)[1],
                readouts={m:adapted_readout(c,m)[1] for m in MEASURES}))
    for original in [flow, triangle]:
        assert injected(original.worker, REG=Path('/unused')).__code__ is original.worker.__code__
    inherited = [flow.QUAL, triangle.QUAL, union.QUAL, evaluator.ARM_QUAL, matched.QUAL, queries.QUAL]
    for p in inherited: assert read(p)['status'] == 'passed'
    sources = [bind(m.__file__) for m in [flow, triangle, evaluator, union, matched, queries]]
    sources += [bind(Path(__file__).with_name(n+'.py')) for n in ['flow_windows_core', 'motif_windows_core',
        'adaptive_reference_core', 'portfolio_probe', 'mst_window_probe', 'portfolio_materialize', 'adaptive_reference_finish',
        'reference_queries', 'reference_geometry', 'query_lines', 'query_lines_core', 'reference_score_v2', 'reference_comparison', 'tile_retrieval']]
    immutable(QUAL, dict(status='passed', source=bind(Path(__file__)), bound_sources=sources,
        inherited_qualifications=[bind(p) for p in inherited], actual_4m_flow_allocation_replayed=bind(flow.OUT),
        all_source_decisions_and_selected_families_exact=True, root_witnesses=witnesses,
        union_allocator_is_the_qualified_function=True, proposal_worker_code_objects_preserved=True,
        empty_gate_closes_without_fits=True, changed_budget_rejected=True, adapter_proofs=proofs,
        inherited_query_and_metric_numerical_functions_unchanged=True, completed_utc=now()))
    print('Actual-support window transfer qualified: exact 4M source replay and bounded adapters.', flush=True)


def stage():
    q = read(QUAL); assert q['status'] == 'passed' and q['source'] == bind(Path(__file__))
    immutable(REG, dict(status='registered', source=bind(Path(__file__)), qualification=bind(QUAL),
        modes=MODES, supports=[2000000,4000000], fitted_reference_count=4000000,
        existing_4m_query_gate_paths={m:str(SOURCES[m][2]) for m in MODES},
        gate_exists_at_registration={m:SOURCES[m][2].exists() for m in MODES},
        selection='Transfer every frozen loss budget passing its existing 4M-reference independent-query gate. Keep 2M and 4M actual support, 4M projection references, and direct512 original owners. No new source gain filter.',
        root_recipe_change='Original R13/R17 use nested256-to512 roots. Both new support cases use the already registered direct512 construction, so compare to their own matched parent and METIS+PageRank control. Do not attribute an old-to-new difference solely to support size.',
        query_methods=METHODS, gate_methods=MEASURES,
        metrics='All six global and tile retrieval/FFR budgets, loading and coverage, source excess, density and pool sensitivity, shape and corrected tissue, inverse candidate budgets, broad geometry, purity and costs. Original gates stay unchanged; FFR and density are separate diagnostics.',
        proposal_policy='Share identical source-only flow proposals between admitted modes. Triangle proposals contribute only to an eligible union; the failed standalone R10 arm is not advanced.',
        no_new_scientific_hypothesis=True, no_automatic_8m_transfer=True, protected_roles_opened=False,
        resource_policy='All work through the existing bounded scheduler and campaign deadline. Per source family: 600s, 4 threads, 8 GiB, 0.6 GiB output bound.',
        registered_utc=now()))
    validate()
    for mode in MODES:
        job('window-actual-support-'+mode+'-admission', [PYTHON, '-m', MODULE+'.window_support_transfer', 'admit', mode],
            seconds=120, threads=1, memory=2, disk=.02, outputs=[admission_path(mode)],
            dependencies=[REG, QUAL, SOURCES[mode][2]], priority=34)
    print('Conditional flow and union transfers registered at actual 2M/4M support.', flush=True)


if __name__ == '__main__':
    {'qualify':qualify, 'stage':stage, 'admit':admit, 'prepare':prepare, 'proposals':proposals,
     'probe':probe, 'stage_case':stage_case, 'materialize':materialize, 'readout':readout}[sys.argv[1]](*sys.argv[2:])
