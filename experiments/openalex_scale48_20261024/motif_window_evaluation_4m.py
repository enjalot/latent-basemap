"""Evaluate the frozen source-admitted R10 proposal families with independent queries."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from .portfolio_materialize import assemble
from .density_shape import output as shape_output
from .map_tissue import output as tissue_output
from .map_tissue_mass_v2 import output as mass_output
from experiments.benchmark_20261019.review_development_reports import bootstrap
import numpy as np
import time
import sys


SOURCE_REG = ROOT/'registrations/round10-motif-window-portfolio-4m-v1.json'
PROBE = ROOT/'reports/round10-motif-window-probe-4m-v1.json'
EVAL = ROOT/'registrations/round10-motif-4m-window-evaluation-v1.json'
OUT = ROOT/'reports/round10-motif-4m-window-query-gate-v1.json'
ARM_QUAL = ROOT/'reports/portfolio-materialize-qualification-v1.json'
PANEL = 'projection-4000000'
METHOD = 'querygeometry_source15_r1'


def score(name, method=METHOD):
    return ROOT/'scores'/name/method/PANEL/'summary.json'


def tile(name):
    return ROOT/'tile-scores'/name/METHOD/PANEL/'summary.json'


def comparison(tag, control, candidates):
    rp = ROOT/'registrations'/('round10-motif-4m-'+tag+'-v1.json')
    out = ROOT/'reports'/rp.name
    immutable(rp, dict(control=str(score(control)), candidates={a:str(score(n)) for a,n in candidates.items()},
        output=str(out), parent_registration=bind(EVAL)))
    job('r10-motif-4m-'+tag, [PYTHON,'-m',MODULE+'.reference_comparison',rp],
        seconds=300, threads=2, memory=6, disk=.01, outputs=[out],
        dependencies=[score(control),*[score(n) for n in candidates.values()]], priority=35)
    return out


def stage():
    reg = read(SOURCE_REG); probe = read(PROBE)
    assert probe['status'] == 'complete' and probe['registration'] == bind(SOURCE_REG)
    assert not probe['query_coordinates_read'] and not probe['query_truth_read']
    selected = list(probe['records'])
    assert {r['arm'] for r in selected} == set(reg['arms'])
    assert reg['selected_from_1m_only'] and reg['reference_count'] == 4000000
    parent = read(reg['parent']['path'])['name']
    names = {r['mode']+'-'+r['arm']:parent+'-motif-'+r['mode']+'-'+r['arm']+'-d2' for r in selected}
    assert len(names) == len(selected)
    qualification = read(ARM_QUAL)
    assert qualification['status'] == 'passed' and qualification['core'] == bind(Path(__file__).with_name('portfolio_materialize.py'))
    baseline = read(reg['baseline_registration']['path'])
    immutable(EVAL, dict(reg, status='registered', source_registration=bind(SOURCE_REG), probe=bind(PROBE),
        names=names, arms={r['mode']+'-'+r['arm']:r['budget'] for r in selected},
        selections={r['mode']+'-'+r['arm']:dict(mode=r['mode'],source_arm=r['arm']) for r in selected},
        portfolio_names={r['mode']+'-'+r['arm']:baseline['names'][r['arm']] for r in selected},
        qualification=bind(ARM_QUAL), materializer=bind(Path(__file__)),
        materializer_core=bind(Path(__file__).with_name('portfolio_materialize.py')),
        finish_core=bind(Path(__file__).with_name('adaptive_reference_finish.py')),
        evaluation='Every arm admitted by its1M independent-query gate is evaluated at4M even if its4M source proxy gain misses1%. All three independent predictors and six budgets remain. Geometric placement is primary. Reapply the unchanged parent/portfolio guards descriptively, preserve failures, and make no automatic8M transfer.',
        preparation_resource_evidence=bind(ROOT/'registrations/reference4m-query-preparation-memory-v1.json'),
        no_query_outcomes_read_for_admission=True, producer=bind(Path(__file__)), registered_utc=now()))
    if not selected:
        immutable(OUT, dict(status='complete', registration=bind(EVAL), source_screen=bind(PROBE), records=[],
            no_source_arms_passed=True, no_query_evaluations_or_4m_transfers=True,
            producer=bind(Path(__file__)), completed_utc=now()))
        print('R10 source screen closed: no arms pass the frozen source gate'); return
    deps = [tile(parent)]
    for arm, name in names.items():
        prefix = 'r10-motif-4m-'+arm
        draft = ROOT/'data/adaptive-reference-drafts'/name/'draft.json'
        fit = ROOT/'fits'/name/'fit.json'
        job(prefix+'-materialize', [PYTHON,'-m',MODULE+'.motif_window_evaluation_4m','materialize',arm],
            fit=True, seconds=300, threads=1, memory=6, disk=.3, outputs=[draft], dependencies=[EVAL,ARM_QUAL], priority=34)
        job(prefix+'-finish', [PYTHON,'-m',MODULE+'.adaptive_reference_finish',EVAL,arm], gpu=True,
            seconds=600, threads=4, memory=32, disk=.3, outputs=[fit], dependencies=[draft], priority=59)
        prep = ROOT/'data/reference-only-queries'/name/'complete.json'
        job(prefix+'-prepare', [PYTHON,'-m',MODULE+'.reference_queries','prepare',name],
            seconds=300, threads=4, memory=4, disk=.05, outputs=[prep], dependencies=[fit], priority=30)
        placements = {}
        for method in reg['query_methods']:
            op = ROOT/'placements'/name/method/'dev_queries.00000000-4096.json'
            placements[method] = op
            if method == METHOD:
                argv = [PYTHON,'-m',MODULE+'.reference_geometry',name]
                dependencies = [prep,placements['micro_source10'],placements['queryfermi_source10']]
            else:
                argv = [PYTHON,'-m',MODULE+'.reference_queries',method,name]; dependencies = [prep]
            job(prefix+'-'+method, argv, gpu=method=='queryfermi_source10', seconds=300,
                threads=4, memory=10 if method=='queryfermi_source10' else 16, disk=.01,
                outputs=[op], dependencies=dependencies, priority=15 if method=='queryfermi_source10' else 30)
            job(prefix+'-score-'+method, [PYTHON,'-m',MODULE+'.reference_score_v2',name,method], gpu=True,
                seconds=300, threads=4, memory=16, disk=.06, outputs=[score(name,method)], dependencies=[op], priority=20)
            deps.append(score(name,method))
        sp = score(name); tp = tile(name); deps.append(tp)
        job(prefix+'-tile', [PYTHON,'-m',MODULE+'.tile_retrieval',sp], seconds=600, threads=4,
            memory=12, disk=.04, outputs=[tp], dependencies=[sp], priority=35)
        excess = ROOT/'reports/source-excess'/name/(METHOD+'.json')
        job(prefix+'-excess', [PYTHON,'-m',MODULE+'.source_excess',sp,excess], seconds=300,
            threads=2, memory=8, disk=.01, outputs=[excess], dependencies=[sp], priority=35)
        source = ROOT/'data/density/openalex-denseon/proj_8m-prefix4000000/complete.json'
        dr = ROOT/'registrations/density'/(name+'.json'); density = ROOT/'reports/density'/(name+'.json')
        job(prefix+'-density-admit', [PYTHON,'-m',MODULE+'.density_stage',fit,source,dr,density],
            seconds=120, threads=1, memory=2, disk=.01, outputs=[dr], dependencies=[fit,source], priority=36)
        job(prefix+'-density', [PYTHON,'-m',MODULE+'.density_map',dr], seconds=600, threads=4,
            memory=6, disk=.01, outputs=[density], dependencies=[dr], priority=37)
        pool = ROOT/'reports/density-anchor-policy'/(name+'.json')
        job(prefix+'-pool', [PYTHON,'-m',MODULE+'.density_pool_check',density,pool], seconds=120,
            threads=1, memory=2, disk=.01, outputs=[pool], dependencies=[density], priority=38)
        for label, module, output, mem in [('shape','density_shape',shape_output(density),8),
                                         ('tissue','map_tissue',tissue_output(density),6)]:
            job(prefix+'-'+label, [PYTHON,'-m',MODULE+'.'+module,'run',density], seconds=600,
                threads=4, memory=mem, disk=.01, outputs=[output], dependencies=[density], priority=95)
        tissue = tissue_output(density)
        jid = 'map-tissue-mass-'+hashlib.sha256(str(tissue).encode()).hexdigest()[:20]
        job(jid, [PYTHON,'-m',MODULE+'.map_tissue_mass_v2','run',tissue], seconds=300, threads=2,
            memory=4, disk=.01, outputs=[mass_output(tissue)],
            dependencies=[tissue,ROOT/'reports/map-tissue-mass-qualification-v2.json'], priority=98)
        control = baseline['names'][read(EVAL)['selections'][arm]['source_arm']]
        deps += [comparison('vs-portfolio-'+arm, control, {arm:name}),tile(control)]
    deps.append(comparison('parent-comparison', parent, names))
    job('r10-motif-4m-readout', [PYTHON,'-m',MODULE+'.motif_window_evaluation_4m','readout'], seconds=300,
        threads=2, memory=6, disk=.02, outputs=[OUT], dependencies=deps, priority=36)
    for p in (ROOT/'queue').glob('r10-motif-4m-*.json'):
        validate(read(read(p)['job']['path']), read(ROOT/'campaign.json'))
    print('R10 independent-query evaluations staged', list(names))


def materialize(arm):
    start = time.monotonic(); reg = read(EVAL)
    assert reg['producer'] == bind(Path(__file__)) and arm in reg['selections']
    for key in ['qualification','materializer_core','finish_core','probe','source_registration']:
        assert bind(reg[key]['path']) == reg[key]
    selection = reg['selections'][arm]; probe = read(PROBE)
    decision = next(r for r in probe['records'] if r['mode'] == selection['mode'] and r['arm'] == selection['source_arm'])
    assert reg['selected_from_1m_only'] and decision['budget'] == reg['arms'][arm]
    bindings = dict(reg['baseline_statistics'], **{selection['mode']:probe['statistics'][selection['mode']]})
    families = {}
    for family, binding in bindings.items():
        assert bind(binding['path']) == binding
        stats = read(binding['path']); assert stats['parent_fit'] == reg['parent']
        assert stats['reference_only_proposals_and_selection'] and not stats['query_coordinates_read_by_proposals']
        families[family] = stats['records']
    records, choices = [], []
    for item in decision['selected']:
        record = families[item['family']][item['parent']]
        assert record['parent'] == item['parent']
        records.append(record); choices.append(item['original_option'])
    assert [r['parent'] for r in records] == list(range(512))
    assert bind(reg['parent']['path']) == reg['parent']; parent = read(reg['parent']['path'])
    assert parent['reference_count'] == parent['fitted_rows'] == reg['reference_count'] == 4000000
    assert not parent['query_interactions']
    for key in ['coordinates','partition']: assert bind(parent[key]['path']) == parent[key]
    partition = read(parent['partition']['path']); world = np.load(parent['coordinates']['path'], mmap_mode='r')
    arrays, geometry = assemble(partition, world, records, choices); owner = arrays['reference_owner']
    oldowner = np.load(partition['owner']['path'], mmap_mode='r')[:len(world)]
    np.testing.assert_array_equal(arrays['ancestor'][owner], oldowner)
    counts = np.bincount(owner); loading = float(np.square(counts.astype(np.float64)).sum()/len(world))
    np.testing.assert_allclose(loading, decision['portfolio_reference_weighted_loading'], rtol=0, atol=1e-10)
    from experiments.openalex_windows_20261024.scale_geometry import Rectangles
    audit = Rectangles(partition).audit(world, arrays['coordinates'])
    assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
    name = reg['names'][arm]; folder = ROOT/'data/adaptive-reference-drafts'/name; folder.mkdir(parents=True)
    saved = {}
    for key, values in arrays.items():
        p = folder/(key+'.npy'); assert not p.exists(); np.save(p, values); saved[key] = bind(p)
    receipt = dict(decision['portfolio'], original_point_weighted_loading=decision['original_reference_weighted_loading'],
        new_point_weighted_loading=loading, selected_families=decision['selected'])
    immutable(folder/'draft.json', dict(status='complete', name=name, parent_fit=reg['parent'], parent_partition=parent['partition'],
        arrays=saved, geometry=geometry, reference_count=len(world), realized_leaves=len(counts), decision=receipt,
        containment=audit, source_statistics=bind(PROBE), registration=bind(EVAL), qualification=reg['qualification'],
        no_new_candidate_optimization=True, query_coordinates_read=False,
        source=bind(Path(__file__)), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('R10 MATERIALIZED', arm, len(counts), loading, flush=True)


def readout():
    reg = read(EVAL); assert reg['producer'] == bind(Path(__file__))
    parent = read(reg['parent']['path'])['name']; gates = reg['query_transfer_gate']
    md = read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']
    assert bind(md['groups']['path']) == md['groups']; groups = np.load(md['groups']['path'])
    def load_tile(name):
        p = tile(name); r = read(p); assert r['status'] == 'complete'
        values = {}
        for key in ['eligible_reference_count','coverage']:
            b = r['arrays'][key]; assert bind(b['path']) == b; values[key] = np.load(b['path'])
        np.testing.assert_allclose(values['eligible_reference_count'].mean(), r['loaded_references']['mean'], atol=1e-12, rtol=0)
        return p, r, values
    pp, p, pa = load_tile(parent)
    cp = ROOT/'reports/round10-motif-4m-parent-comparison-v1.json'; comparisons = read(cp)
    records = []
    for arm, name in reg['names'].items():
        tp, t, ta = load_tile(name); bp, b, ba = load_tile(reg['portfolio_names'][arm])
        dp = ROOT/'reports'/('round10-motif-4m-vs-portfolio-'+arm+'-v1.json'); comparison_result = read(dp)
        gp = next(x for x in comparisons['records'] if x['name'] == arm)
        gb = next(x for x in comparison_result['records'] if x['name'] == arm)
        parent_ratio = t['loaded_references']['mean']/p['loaded_references']['mean']
        portfolio_ratio = t['loaded_references']['mean']/b['loaded_references']['mean']
        coverage = float((ta['coverage']-pa['coverage']).mean())
        tests = dict(parent_loading=parent_ratio<=1-gates['parent_mean_loading_reduction_at_least'],
            portfolio_loading=portfolio_ratio<=1-gates['minimum_additional_mean_loading_reduction_vs_portfolio'],
            parent_coverage=coverage>=-gates['parent_mean_coverage_loss_at_most'],
            parent_B15=gp['ci95'][0][0]>=gates['paired_B15_lower_vs_parent_and_portfolio_at_least'],
            portfolio_B15=gb['ci95'][0][0]>=gates['paired_B15_lower_vs_parent_and_portfolio_at_least'],
            parent_B2000=gp['ci95'][2][0]>=gates['paired_B2000_lower_vs_parent_and_portfolio_at_least'],
            portfolio_B2000=gb['ci95'][2][0]>=gates['paired_B2000_lower_vs_parent_and_portfolio_at_least'])
        contrasts = {}
        for label, baseline in [('parent',pa),('portfolio',ba)]:
            contrasts[label] = {}
            for metric in ['eligible_reference_count','coverage']:
                delta = ta[metric]-baseline[metric]
                contrasts[label][metric] = dict(mean=float(delta.mean()),ci95=bootstrap(delta,groups).tolist())
        records.append(dict(arm=arm, name=name, mean_loading_ratio_to_parent=parent_ratio,
            mean_loading_ratio_to_portfolio=portfolio_ratio, coverage_difference_from_parent=coverage,
            tile=bind(tp), portfolio_tile=bind(bp), global_comparison_to_parent=gp,
            global_comparison_to_portfolio=gb, paired_tile_differences=contrasts,
            gate_components=tests, four_million_replication_gate=all(tests.values())))
    immutable(OUT, dict(status='complete', registration=bind(EVAL), original_registration=bind(SOURCE_REG),
        source_screen=bind(PROBE), parent_tile=bind(pp), parent_comparison=bind(cp), records=records,
        uncertainty='Exploratory paired public-development identity-family intervals, 2000 fixed-seed draws. No fit-seed or adaptive-selection uncertainty.',
        density_and_geometry_are_separate_diagnostics=True, protected_roles_opened=False,
        producer=bind(Path(__file__)), completed_utc=now()))
    print(json.dumps([dict(arm=r['arm'], loading_parent=r['mean_loading_ratio_to_parent'],
        loading_portfolio=r['mean_loading_ratio_to_portfolio'], replicated4m=r['four_million_replication_gate']) for r in records]))


def admit():
    assert not EVAL.exists()
    rp = ROOT/'registrations/round10-evaluation-producer-admission-4m-v1.json'
    immutable(rp, dict(status='admitted', source_registration=bind(SOURCE_REG),
        producer=bind(Path(__file__)), assembler_qualification=bind(ARM_QUAL),
        inherited_gates=read(SOURCE_REG)['query_transfer_gate'],
        source_screen_not_yet_complete=not PROBE.exists(), no_query_outcomes_read=True,
        policy='Evaluate every1M-query-admitted arm at4M without filtering on the4M source proxy. Preserve qualified assembler and all original query/scoring numerical cores, explicit outputs and hard resource bounds; no automatic8M transfer.', admitted_utc=now()))
    identifier = 'r10-motif-4m-stage-evaluation'
    job(identifier, [PYTHON,'-m',MODULE+'.motif_window_evaluation_4m','stage'], seconds=120,
        threads=1, memory=2, disk=.02, outputs=[EVAL], dependencies=[PROBE,rp], priority=30)
    validate(read(ROOT/'specs'/(identifier+'.job.json')), read(ROOT/'campaign.json'))
    print('R10 evaluator admitted behind its source-only probe')


if __name__ == '__main__': {'admit':admit,'stage':stage,'materialize':materialize,'readout':readout}[sys.argv[1]](*sys.argv[2:])
