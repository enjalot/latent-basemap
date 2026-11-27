"""Qualified query and metric followups for the frozen R24 source screen."""
from .common import *
from . import leaf_metric as experiment
from . import query_multistart as multistart
from . import query_multistart_v2 as repair
from . import reference_query_extension_score_v2 as scorer
from . import reference_queries, reference_geometry, query_lines
from . import reference_comparison, tile_retrieval, canonical_density_contrasts
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
from experiments.openalex_windows_20261024.scale_readout import array
from experiments.benchmark_20261019.review_development_reports import bootstrap
import copy
import numpy as np
import sys
import time


REG = ROOT/'registrations/round24-leaf-metric-evaluation-v1.json'
QUAL = ROOT/'reports/leaf-metric-evaluation-qualification-v1.json'
BASE = ROOT/'reports/leaf-metric-evaluation'
METHODS = ['micro_source10', 'queryfermi_source10', 'querygeometry_source15_r1',
           'querylines8_s1', 'querylines8_s2', *multistart.METHODS]
SCORED = ['querylines8_s2', *multistart.METHODS]
PRIMARY = multistart.PRIMARY


def case(count, dose):
    count, dose = int(count), str(dose)
    assert dose in ['baseline', *experiment.core.ARMS]
    source_reg, _, source_out = experiment.paths(count)
    source = read(source_reg)
    name = source['baseline_name'] + (f'-leaf-metric-{dose}' if dose != 'baseline' else '')
    key = f'{count//1000000}m-{dose}'
    return dict(key=key, name=name, count=count, dose=dose, arm=dose, panel=source['panel'],
        source_registration=source_reg, source_output=source_out,
        fit=ROOT/'fits'/name/'fit.json',
        multistart_registration=ROOT/'registrations/leaf-metric-evaluation'/(key+'-multistart.json'),
        line_registration=ROOT/'registrations/leaf-metric-evaluation'/(key+'-lines.json'),
        gate=BASE/(key+'-gate.json'), admission=BASE/(key+'-admitted.json'))


def score_path(c, method):
    return ROOT/'scores'/c['name']/method/c['panel']/'summary.json'


def tile_path(c, method):
    return ROOT/'tile-scores'/c['name']/method/c['panel']/'summary.json'


def density_path(c):
    return ROOT/'reports/density'/(c['name']+'.json')


def numerical_modules():
    from . import leaf_refinement_evaluation as predecessor
    return [predecessor, experiment, multistart, repair, scorer, reference_queries, reference_geometry,
            query_lines, reference_comparison, tile_retrieval, canonical_density_contrasts]


def validate():
    experiment.validate(); repair.validate()
    q = read(QUAL)
    assert q['status'] == 'passed' and q['source'] == bind(Path(__file__))
    for binding in q['numerical_sources']:
        assert bind(binding['path']) == binding
    if REG.exists():
        r = read(REG)
        assert r['source'] == bind(Path(__file__)) and r['qualification'] == bind(QUAL)
        assert r['experiment'] == bind(experiment.MASTER)


def qualify():
    experiment.validate(); repair.validate()
    assert injected(multistart.place, task=repair.task).__code__ is multistart.place.__code__
    assert injected(scorer.run).__code__ is scorer.run.__code__
    assert read(experiment.previous.PLAN_QUAL)['status'] == 'passed'
    witnesses = []
    for n in [1000000, 4000000]:
        c = case(n, 'baseline'); f = read(c['fit']); p = read(f['partition']['path'])
        owners = array(p['owner']); anchors = array(f['query_source15'])
        assert owners.shape == (n+4096,) and anchors.shape == (4096, 15)
        assert (owners[:n][anchors] == owners[n:, None]).all()
        assert (score_path(c, multistart.BASELINE)).exists()
        assert (ROOT/'data/reference-only-queries'/c['name']/'complete.json').exists()
        if n == 4000000:
            assert score_path(c, PRIMARY).exists() and tile_path(c, PRIMARY).exists()
        witnesses.append(dict(reference_count=n, frozen_query_anchor_memberships_valid=True,
            baseline_line_score_available=True, four_start_score_reused=n == 4000000))
    policy_checks = []
    for source_passed in [False, True]:
        for axis in [False, True]:
            for oriented in [False, True]:
                prior = dict(axis_metric=axis, oriented_metric=oriented)
                result = selected_arms(source_passed, prior)
                expected = list(experiment.core.ARMS) if source_passed else [a for a in experiment.core.ARMS if prior[a]]
                assert result == expected
                policy_checks.append(dict(primary_source_passed=source_passed, prior=prior, admitted=result))
    immutable(QUAL, dict(status='passed', source=bind(Path(__file__)),
        source_admission_policy_replay=policy_checks,
        numerical_sources=[bind(m.__file__) for m in numerical_modules()],
        source_plan_qualification=bind(experiment.previous.PLAN_QUAL), witnesses=witnesses,
        original_query_placement_and_scorer_code_objects_preserved=True,
        query_bounds_qualification=bind(repair.core.QUAL),
        gate='Existing paired-family bootstrap and R24 predeclared thresholds; no new estimator. Both axis and oriented arms are retained when the primary source gate passes.',
        refined_map_query_outcomes_read=False, completed_utc=now()))
    print('R24 evaluation adapter qualified; original numerical query and scoring functions retained.', flush=True)


def materialize(c):
    start = time.monotonic(); source = read(c['source_output'])
    assert source['status'] == 'complete' and source['registration'] == bind(c['source_registration'])
    arm = next(a for a in source['arms'] if a['arm'] == c['arm'])
    assert bind(arm['coordinates']['path']) == arm['coordinates']
    baseline = case(c['count'], 'baseline'); original = read(baseline['fit'])
    oldp = read(original['partition']['path']); n = c['count']
    world = array(arm['coordinates']); anchors = array(original['query_source15'])
    owners = array(oldp['owner'])
    assert world.shape == (n, 2) and (owners[:n][anchors] == owners[n:, None]).all()
    # This is the first query-coordinate construction after the reference source screen froze.
    centers = world[anchors[:, 0]]
    np.testing.assert_array_equal(Rectangles(oldp).route(centers)[0][:, 1], owners[n:])
    folder = ROOT/'partitions'/c['name']; folder.mkdir(parents=True)
    initial = folder/'initial.npy'; np.save(initial, np.vstack([world, centers]))
    p = copy.deepcopy(oldp)
    p.update(name=c['name'], initial=bind(initial), parent_partition=original['partition'],
        source_support_rows=2000000, registration=bind(REG),
        method='reference_fixed_hierarchy_leaf_metric',
        geometry_and_membership_unchanged=True, leaf_metric_source=bind(c['source_output']),
        created_utc=now(), completed_utc=now())
    pf = folder/'partition.json'; immutable(pf, p)
    audit = Rectangles(oldp).audit(array(original['coordinates']), world)
    assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
    f = copy.deepcopy(original)
    f.update(name=c['name'], parent=bind(baseline['fit']), partition=bind(pf), coordinates=arm['coordinates'],
        local=arm['coordinates'], local_coordinates_are_world=True, source_support_rows=2000000,
        registration=bind(REG), qualification=bind(QUAL), source=bind(Path(__file__)),
        additional_optimizer_updates=0, metric_arm=c['arm'], metric_changes_only_in_split_leaves=True,
        source_screen=bind(c['source_output']), source_proxy=arm,
        engine='Qualified bounded anisotropic metric selection within the fixed R7 hierarchy',
        query_source_anchor_lookup_reused=True, query_ownership_and_loading_unchanged=True,
        containment=audit, elapsed_seconds=time.monotonic()-start,
        timing_note='This receipt measures assembly and audit only. Finite metric-selection costs are in the source-screen blocks and scheduler receipts; no optimizer updates are added.',
        completed_utc=now())
    immutable(c['fit'], f)
    return f


def multi_registration(c):
    f = read(c['fit'])
    immutable(c['multistart_registration'], dict(status='registered', parent_name=c['name'],
        parent_fit=bind(c['fit']), query_methods=multistart.METHODS, primary_method=PRIMARY,
        baseline=multistart.BASELINE, reference_count=c['count'], panel=c['panel'], source_support_rows=2000000,
        qualification=bind(multistart.QUAL), gates=read(experiment.MASTER)['query_gate'],
        evaluation_registration=bind(REG), source=bind(Path(__file__)), registered_utc=now()))
    assert f['reference_count'] == c['count']


def validate_multi(c, path):
    validate(); r = read(path)
    assert Path(path) == c['multistart_registration']
    assert r['parent_fit'] == bind(c['fit']) and r['evaluation_registration'] == bind(REG)
    assert r['source'] == bind(Path(__file__)) and r['query_methods'] == multistart.METHODS
    return r


def place(count, dose):
    c = case(count, dose)
    def publish(path, value):
        repair.publish(path, dict(value, leaf_metric_evaluation=bind(REG)))
    function = injected(multistart.place, paths=lambda n: (str(n), c['key'], c['multistart_registration'], c['gate']),
        validate=lambda path: validate_multi(c, path), task=repair.task, write=publish)
    assert function.__code__ is multistart.place.__code__
    function(c['count'])


def score(count, dose, method):
    validate(); c = case(count, dose)
    rp = c['line_registration'] if method == multistart.BASELINE else c['multistart_registration']
    placement = read(ROOT/'placements'/c['name']/method/'dev_queries.00000000-4096.json')
    assert placement['registration'] == bind(rp) and placement['fit'] == bind(c['fit'])
    if method in multistart.METHODS:
        assert placement['implementation_admission'] == bind(repair.REG)
        assert placement['leaf_metric_evaluation'] == bind(REG)
    def publish(path, value):
        identity = dict(value['identity'], source_support_rows=2000000, fitted_reference_count=c['count'],
            root_hierarchy_recipe='256 coarse owners subdivided to512, R7b0010 adaptive hierarchy',
            training_rows_field_semantics='fitted reference rows; source support is source_support_rows')
        write(path, dict(value, identity=identity, source_support_rows=2000000,
            leaf_metric_evaluation=bind(REG), score_adapter=bind(Path(__file__)), numerical_scorer_unchanged=True))
    function = injected(scorer.run, write=publish)
    assert function.__code__ is scorer.run.__code__
    function(str(rp), c['name'], method)


def score_jobs(c, methods):
    for method in methods:
        placement = ROOT/'placements'/c['name']/method/'dev_queries.00000000-4096.json'
        score = score_path(c, method); prefix = 'r24-'+c['key']+'-'+method
        job(prefix+'-score', [PYTHON, '-m', MODULE+'.leaf_metric_evaluation', 'score', c['count'], c['dose'], method],
            gpu=True, seconds=300, threads=4, memory=8 if c['count'] == 1000000 else 16, disk=.03,
            outputs=[score], dependencies=[placement, REG, QUAL], priority=27)
        job(prefix+'-tile', [PYTHON, '-m', MODULE+'.tile_retrieval', score], seconds=600, threads=4,
            memory=6 if c['count'] == 1000000 else 12, disk=.03,
            outputs=[tile_path(c, method)], dependencies=[score], priority=35)
        excess = ROOT/'reports/source-excess'/c['name']/(method+'.json')
        job(prefix+'-excess', [PYTHON, '-m', MODULE+'.source_excess', score, excess],
            seconds=300, threads=2, memory=4, disk=.01, outputs=[excess], dependencies=[score], priority=35)


def stage_multistart(c):
    multi_registration(c)
    placements = [ROOT/'placements'/c['name']/m/'dev_queries.00000000-4096.json' for m in multistart.METHODS]
    baseline = ROOT/'placements'/c['name']/multistart.BASELINE/'dev_queries.00000000-4096.json'
    job('r24-'+c['key']+'-multistart', [PYTHON, '-m', MODULE+'.leaf_metric_evaluation', 'place', c['count'], c['dose']],
        seconds=600, threads=4, memory=6, disk=.03, outputs=placements,
        dependencies=[baseline, REG, QUAL, c['multistart_registration']], priority=38)


def stage_map(c):
    materialize(c); prefix = 'r24-'+c['key']
    pp = ROOT/'data/reference-only-queries'/c['name']/'complete.json'
    placements = {m: ROOT/'placements'/c['name']/m/'dev_queries.00000000-4096.json' for m in METHODS}
    job(prefix+'-prepare', [PYTHON, '-m', MODULE+'.reference_queries', 'prepare', c['name']],
        seconds=300, threads=4, memory=4, disk=.03, outputs=[pp], dependencies=[c['fit'], REG, QUAL], priority=34)
    for method in METHODS[:2]:
        gpu = method.startswith('queryfermi')
        job(prefix+'-'+method, [PYTHON, '-m', MODULE+'.reference_queries', method, c['name']],
            gpu=gpu, seconds=180, threads=4, memory=4, disk=.01,
            outputs=[placements[method]], dependencies=[pp], priority=57 if gpu else 34)
    job(prefix+'-geometry', [PYTHON, '-m', MODULE+'.reference_geometry', c['name']],
        seconds=300, threads=4, memory=4, disk=.01, outputs=[placements[METHODS[2]]],
        dependencies=[pp, *[placements[m] for m in METHODS[:2]]], priority=34)
    immutable(c['line_registration'], dict(parent_name=c['name'], parent_fit=bind(c['fit']),
        query_methods=METHODS[3:5], qualification=bind(ROOT/'reports/query-lines-qualification-v1.json'),
        reference_count=c['count'], source_support_rows=2000000, evaluation_registration=bind(REG),
        source=bind(Path(__file__)), registered_utc=now()))
    job(prefix+'-lines', [PYTHON, '-m', MODULE+'.query_lines', c['line_registration']],
        seconds=600, threads=4, memory=6, disk=.02, outputs=[placements[m] for m in METHODS[3:5]],
        dependencies=[placements[METHODS[2]]], priority=34)
    stage_multistart(c); score_jobs(c, SCORED)
    population = 'ref_heldout-prefix1000000' if c['count'] == 1000000 else 'proj_8m-prefix4000000'
    source = ROOT/'data/density/openalex-denseon'/population/'complete.json'; assert source.exists()
    dr = ROOT/'registrations/density'/(c['name']+'.json'); density = density_path(c)
    job(prefix+'-density-admit', [PYTHON, '-m', MODULE+'.density_stage', c['fit'], source, dr, density],
        seconds=120, threads=1, memory=2, disk=.01, outputs=[dr], dependencies=[c['fit'], source], priority=36)
    job(prefix+'-density', [PYTHON, '-m', MODULE+'.density_map', dr], seconds=600, threads=4,
        memory=6, disk=.01, outputs=[density], dependencies=[dr], priority=37)
    baseline = case(c['count'], 'baseline'); comparisons = []
    for method, label in [(PRIMARY, 'primary'), (multistart.BASELINE, 'line')]:
        rp = ROOT/'registrations/leaf-metric-evaluation'/(c['key']+'-'+label+'-comparison.json')
        out = BASE/(c['key']+'-'+label+'-comparison.json'); comparisons.append(out)
        immutable(rp, dict(control=str(score_path(baseline, method)), candidates={label: str(score_path(c, method))},
            output=str(out), parent_registration=bind(REG)))
        job(prefix+'-'+label+'-compare', [PYTHON, '-m', MODULE+'.reference_comparison', rp],
            seconds=300, threads=2, memory=6, disk=.02, outputs=[out],
            dependencies=[score_path(baseline, method), score_path(c, method)], priority=35)
    dp = BASE/(c['key']+'-density-comparison.json')
    job(prefix+'-density-compare', [PYTHON, '-m', MODULE+'.leaf_metric_evaluation', 'density_pair', c['count'], c['dose']],
        seconds=600, threads=1, memory=3, disk=.01, outputs=[dp],
        dependencies=[density_path(baseline), density], priority=38)
    job(prefix+'-readout', [PYTHON, '-m', MODULE+'.leaf_metric_evaluation', 'readout', c['count'], c['dose']],
        seconds=300, threads=2, memory=6, disk=.02, outputs=[c['gate']],
        dependencies=[*comparisons, dp, tile_path(c, PRIMARY), tile_path(baseline, PRIMARY)], priority=39)


def density_pair(count, dose):
    validate(); c = case(count, dose); baseline = case(count, 'baseline')
    paths = [density_path(baseline), density_path(c)]; a, b = [read(p) for p in paths]
    assert a['status'] == b['status'] == 'complete' and a['source_radii'] == b['source_radii']
    assert a['reference_count'] == b['reference_count'] == c['count']
    source = read(a['source_radii']['path']); assert bind(a['source_radii']['path']) == a['source_radii']
    h, x, y, ids = array(source['radii']), array(a['map_radii']), array(b['map_radii']), array(source['ids'])
    assert h.shape == x.shape == y.shape == ids.shape
    for d in [a, b]:
        assert bind(d['registration']['path']) == d['registration']
        assert read(d['registration']['path'])['coordinates'] == d['coordinates']
    selected = np.flatnonzero(h > .001)[:8000]
    result = canonical_density_contrasts.paired(h[selected], x[selected], y[selected])
    for d, estimate in zip([a, b], result['estimates'][:2]):
        if estimate is not None:
            np.testing.assert_allclose(estimate, d['density']['0.001']['spearman'], rtol=0, atol=1e-14)
    immutable(BASE/(c['key']+'-density-comparison.json'), dict(status='complete', registration=bind(REG),
        control=bind(paths[0]), candidate=bind(paths[1]), source_radii=a['source_radii'], paired=result,
        uncertainty='2000 paired IID-anchor reranking draws, conditional on fixed maps and source pool.',
        source=bind(Path(__file__)), completed_utc=now()))


def readout(count, dose):
    validate(); c = case(count, dose); baseline = case(count, 'baseline')
    comparison = BASE/(c['key']+'-primary-comparison.json'); d = read(comparison)
    assert d['status'] == 'complete' and len(d['records']) == 1
    record = d['records'][0]; assert record['score'] == bind(score_path(c, PRIMARY))
    assert d['control'] == bind(score_path(baseline, PRIMARY))
    groups = array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    tiles = [read(tile_path(x, PRIMARY)) for x in [baseline, c]]
    ta = [{k: array(t['arrays'][k]) for k in ['recall', 'coverage', 'eligible_reference_count', 'budget_labels']} for t in tiles]
    for key in ['coverage', 'eligible_reference_count', 'budget_labels']:
        np.testing.assert_array_equal(ta[0][key], ta[1][key])
    delta = ta[1]['recall']-ta[0]['recall']; cis = [bootstrap(delta[:, j], groups).tolist() for j in range(6)]
    g = read(experiment.MASTER)['query_gate']
    checks = dict(B15_mean=record['differences'][0] >= g['minimum_mean_B15_gain'],
        B15_lower=record['ci95'][0][0] > g['minimum_B15_paired_lower'],
        B2000_lower=record['ci95'][2][0] >= g['minimum_B2000_paired_lower'],
        FFR01_lower=record['ci95'][4][0] >= g['minimum_FFR01_paired_lower'],
        FFR1_lower=record['ci95'][5][0] >= g['minimum_FFR1_paired_lower'],
        tile_B15_lower=cis[0][0] >= g['minimum_tile_B15_paired_lower'])
    immutable(c['gate'], dict(status='complete', query_evaluated=True, query_gate_passed=all(checks.values()),
        registration=bind(REG), source_registration=bind(c['source_registration']),
        reference_count=c['count'], source_support_rows=2000000, arm=c['arm'],
        comparison=bind(comparison), primary_global=record, gate_components=checks,
        tile_differences=delta.mean(0).tolist(), tile_ci95=cis,
        loading_and_coverage_identical=True, density_comparison=bind(BASE/(c['key']+'-density-comparison.json')),
        uncertainty='2000 pointwise paired identity-family draws, conditional on these public development queries and maps. No method-selection, multiplicity or optimizer-seed adjustment.',
        source=bind(Path(__file__)), completed_utc=now()))
    print('R24 query gate', c['key'], all(checks.values()), record['differences'][0], flush=True)


def cross_arm_jobs(count, admitted):
    """Retain oriented-versus-axis effects without selecting a winning arm."""
    if set(admitted) != set(experiment.core.ARMS):
        return
    baseline = case(count, 'axis_metric'); candidate = case(count, 'oriented_metric')
    for method, label in [(PRIMARY, 'primary'), (multistart.BASELINE, 'line')]:
        rp = ROOT/'registrations/leaf-metric-evaluation'/f'{count//1000000}m-oriented-vs-axis-{label}.json'
        out = BASE/rp.name
        immutable(rp, dict(control=str(score_path(baseline, method)),
            candidates={'oriented_minus_axis': str(score_path(candidate, method))},
            output=str(out), parent_registration=bind(REG)))
        job(f'r24-{count//1000000}m-oriented-vs-axis-{label}',
            [PYTHON, '-m', MODULE+'.reference_comparison', rp],
            seconds=300, threads=2, memory=6, disk=.02, outputs=[out],
            dependencies=[score_path(baseline, method), score_path(candidate, method)], priority=35)


def selected_arms(source_passed, prior_passed):
    assert set(prior_passed).issubset(set(experiment.core.ARMS))
    return [arm for arm in experiment.core.ARMS if source_passed or prior_passed.get(arm, False)]


def admit(count):
    validate(); count = int(count); source = read(experiment.paths(count)[2])
    assert source['status'] == 'complete'
    assert source['source_gate_passed'] == source['both_metrics_admitted_by_primary']
    prior = {arm: read(case(1000000, arm)['gate']) for arm in experiment.core.ARMS} if count == 4000000 else {}
    selected = selected_arms(source['source_gate_passed'], {arm: r['query_gate_passed'] for arm, r in prior.items()})
    eligible = []
    for arm in experiment.core.ARMS:
        c = case(count, arm)
        if arm in selected:
            eligible.append(c)
        else:
            immutable(c['gate'], dict(status='complete', query_evaluated=False, query_gate_passed=False,
                source_gate_passed=False, source_report=bind(experiment.paths(count)[2]),
                registration=bind(REG), arm=arm,
                prior_query_gate=bind(case(1000000, arm)['gate']) if prior else None,
                reason='Neither the primary source gate nor this arm\'s prior-scale query gate admitted it.', completed_utc=now()))
    if eligible:
        baseline = case(count, 'baseline')
        if count == 1000000:
            stage_multistart(baseline); score_jobs(baseline, multistart.METHODS)
        else:
            assert score_path(baseline, PRIMARY).exists() and tile_path(baseline, PRIMARY).exists()
        for c in eligible:
            stage_map(c)
        cross_arm_jobs(count, selected)
    immutable(BASE/f'{count//1000000}m-admitted.json', dict(status='complete', registration=bind(REG),
        source_report=bind(experiment.paths(count)[2]), arms=selected,
        both_arms_admitted_by_primary=source['source_gate_passed'], completed_utc=now()))
    if count == 1000000:
        job('r24-leaf-metric-4m-query-admit',
            [PYTHON, '-m', MODULE+'.leaf_metric_evaluation', 'admit', 4000000],
            seconds=300, threads=2, memory=4, disk=.3, outputs=[BASE/'4m-admitted.json'],
            dependencies=[REG, QUAL, experiment.paths(4000000)[2],
                          *[case(1000000, arm)['gate'] for arm in experiment.core.ARMS]], priority=35)
    print('R24 query metric arms admitted', count, selected, flush=True)


def stage():
    validate()
    immutable(REG, dict(status='registered', source=bind(Path(__file__)), qualification=bind(QUAL),
        experiment=bind(experiment.MASTER), query_methods=METHODS, scored_methods=SCORED,
        primary_method=PRIMARY, source_support_rows=2000000,
        selection=read(experiment.MASTER)['query_policy'],
        gates=read(experiment.MASTER)['query_gate'],
        baseline='Same R7b0010 map with the same four-start inserter. Existing4M baseline reused;1M baseline computed on demand. Each refined map also receives the full original preparation/micro/Fermi/geometry/line chain before the unchanged four-start search.',
        queries='Only after source coordinates freeze. Fixed memberships permit exact reuse of source15 identities; query centers, scales and stencils are recomputed against the new reference map.',
        metrics='Full six-budget scores for line2 and both multistart checkpoints. Paired primary and descriptive line2 cross-map comparisons versus the unchanged hierarchy and between oriented and axis metrics; paired fixed-source-anchor density versus baseline. Generic qualified metric sweeps add profiles, broadgeometry, purity, shape and corrected fog/collapse.',
        source_and_query_axes_separate=True, protected_roles_opened=False, registered_utc=now()))
    for n in [1000000]:
        dependencies = [REG, QUAL, experiment.paths(n)[2]]
        job(f'r24-leaf-metric-{n//1000000}m-query-admit',
            [PYTHON, '-m', MODULE+'.leaf_metric_evaluation', 'admit', n],
            seconds=300, threads=2, memory=4, disk=.3,
            outputs=[BASE/f'{n//1000000}m-admitted.json'],
            dependencies=dependencies, priority=35)
    print('R24 conditional query evaluation registered before any refined query result.', flush=True)


if __name__ == '__main__':
    {'qualify': qualify, 'stage': stage, 'admit': admit, 'place': place,
     'score': score, 'density_pair': density_pair, 'readout': readout}[sys.argv[1]](*sys.argv[2:])
