"""R25 admission and matched evaluation through unchanged numerical functions."""
from .common import *
from . import reference_voxel_refit as experiment
from . import reference_queries, reference_score_v2, reference_comparison, tile_retrieval
from . import canonical_density_contrasts
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from experiments.openalex_windows_20261024.scale_readout import array
from experiments.benchmark_20261019.review_development_reports import bootstrap
import numpy as np
import sys


REG = ROOT/'registrations/round25-reference-voxel-evaluation-v1.json'
QUAL = ROOT/'reports/reference-voxel-evaluation-qualification-v1.json'
BASE = ROOT/'reports/reference-voxel-evaluation'
METHODS = experiment.METHODS
PRIMARY = experiment.PRIMARY
CASES = [(2, 1000000), (4, 1000000), (2, 4000000), (4, 4000000)]


def case(support, count, arm):
    c = experiment.paths(support, count)
    assert arm in ['baseline', *experiment.ARMS]
    name = c['baseline']['cold'] if arm == 'baseline' else c['names'][arm]
    key = f'support{c["support"]}m-ref{c["count"]//1000000}m-{arm}'
    return dict(c, arm=arm, name=name, key=key, fit=ROOT/'fits'/name/'fit.json',
        gate=BASE/(key+'-gate.json'))


def score_path(c, method):
    return ROOT/'scores'/c['name']/method/c['panel']/'summary.json'


def tile_path(c, method):
    return ROOT/'tile-scores'/c['name']/method/c['panel']/'summary.json'


def density_path(c):
    return ROOT/'reports/density'/(c['name']+'.json')


def source_admits(source_passed, committed_transfer):
    return bool(source_passed or committed_transfer)


def gate_checks(record, tile_ci, thresholds):
    assert len(record['differences']) == len(record['ci95']) == len(tile_ci) == 6
    return dict(B15_mean=record['differences'][0] >= thresholds['minimum_B15_mean_gain'],
        B15_lower=record['ci95'][0][0] > thresholds['minimum_B15_paired_lower'],
        **{f'other_global_budget_{j}_lower': record['ci95'][j][0] >= thresholds['minimum_other_global_budget_paired_lower']
           for j in range(1, 6)},
        tile_B15_lower=tile_ci[0][0] >= thresholds['minimum_tile_B15_paired_lower'])


def numerical_sources():
    modules = [experiment, reference_queries, reference_score_v2, reference_comparison,
               tile_retrieval, canonical_density_contrasts]
    paths = [Path(m.__file__) for m in modules]
    paths += [REPO/'experiments/benchmark_20261019/metrics.py',
              REPO/'experiments/openalex_windows_20261024/scale_geometry.py',
              REPO/'experiments/openalex_windows_20261024/source_micro_core.py',
              REPO/'experiments/openalex_windows_20261024/query_fermi_core_v2.py',
              REPO/'experiments/openalex_windows_20261024/query_fermi_nd_v3.py',
              REPO/'experiments/openalex_windows_20261024/gpu_rank_v2.py']
    return paths


def qualify():
    from experiments.benchmark_20261019 import metrics
    from experiments.benchmark_20261019.truth import array_sha256
    experiment.validate()
    inherited = []
    for p in [experiment.QUAL, ROOT/'reports/support-voxel-qualification-v1.json',
              ROOT/'reports/tile-retrieval-qualification-v1.json',
              WINDOW/'reports/round39-query-nd-qualification-v3.json',
              WINDOW/'reports/round20-source-chart-qualification-v1.json',
              WINDOW/'reports/gpu-rank-qualification-v2.json']:
        q = read(p); assert q['status'] == 'passed'
        if 'core' in q: assert bind(q['core']['path']) == q['core']
        inherited.append(bind(p))
    assert injected(reference_score_v2.run).__code__ is reference_score_v2.run.__code__
    rng = np.random.default_rng(2026102510); records = []
    for dimension in [2, 3]:
        for collapsed in [False, True]:
            refs = rng.normal(size=(96, dimension)); refs[1:6] = refs[0]
            queries = rng.normal(size=(7, dimension))
            if collapsed: refs[:] = 0; queries[:] = 0
            ri = np.arange(96, dtype=np.int64); qi = np.arange(100, 107, dtype=np.int64); qi[0] = 0
            ro = np.repeat(np.arange(3), 32); qo = np.arange(7)%3
            truth_ids = []
            for row in range(7):
                inside = ri[(ro == qo[row]) & (ri != qi[row])][::-1]
                outside = ri[(ro != qo[row]) & (ri != qi[row])][::-1]
                truth_ids.append(np.r_[inside[:8], outside[:8]])
            truth = dict(offsets=np.arange(0, 113, 16, dtype=np.int64), ids=np.concatenate(truth_ids),
                weights=np.tile(np.r_[np.ones(14), .5, .5], 7), query_ids_sha256=array_sha256(qi),
                reference_ids_set_sha256=array_sha256(ri))
            rank, eo, ei = tile_retrieval.ranks(queries, refs, qi, ri, truth, qo, ro)
            kwargs = dict(budgets=metrics.PRIMARY_BUDGETS, scaled_fractions=metrics.SCALED_FRACTIONS,
                eligible_offsets=eo, eligible_ids=ei)
            fast = metrics.score_exact(queries, refs, qi, ri, truth, rank_result=rank, **kwargs)
            slow = metrics.score_exact(queries, refs, qi, ri, truth, **kwargs)
            checked = []
            for key, value in fast.items():
                if isinstance(value, np.ndarray):
                    np.testing.assert_array_equal(value, slow[key]); checked.append(key)
            records.append(dict(dimension=dimension, collapsed=collapsed, self_exclusion=True,
                fractional_source_ties=True, arrays=checked, exact_masked_dense_oracle=True))
    policy = []
    for source in [False, True]:
        for committed in [False, True]:
            admitted = source_admits(source, committed)
            assert admitted == (source or committed)
            policy.append(dict(source_passed=source, committed_transfer=committed, both_arms_admitted=admitted))
    thresholds = dict(minimum_B15_mean_gain=.001, minimum_B15_paired_lower=0.,
        minimum_other_global_budget_paired_lower=-.002, minimum_tile_B15_paired_lower=-.002)
    record = dict(differences=[.001]*6, ci95=[[.0001, .002]]+[[0., .002] for _ in range(5)])
    tile_ci = [[0., .002] for _ in range(6)]
    assert all(gate_checks(record, tile_ci, thresholds).values())
    rejected = []
    for j in range(1, 6):
        changed = dict(record, ci95=[list(x) for x in record['ci95']]); changed['ci95'][j][0] = -.0020001
        assert not all(gate_checks(changed, tile_ci, thresholds).values()); rejected.append(j)
    witnesses = []
    for support, count in CASES:
        c = experiment.paths(support, count); p = read(c['baseline']['partition']); g = read(c['baseline']['graph'])
        tf = ROOT/'fits'/c['teacher']/'fit.json'; f = read(tf); tp = read(f['partition']['path'])
        assert f['training_rows'] == support*1000000 and f['dimension'] == 3
        assert g['partition'] == bind(c['baseline']['partition'])
        assert tp['same_source_owners_as'] == p['original_partition']
        assert p['reference_count'] == count and p['query_offset'] == count
        for key in ['owner', 'ids']: assert bind(p[key]['path']) == p[key]
        assert len(np.load(p['ids']['path'], mmap_mode='r')) == count+4096
        witnesses.append(dict(support=support*1000000, references=count,
            partition=bind(c['baseline']['partition']), graph=bind(c['baseline']['graph']),
            voxel_teacher=bind(tf), same_source_owner_partition=True))
    immutable(QUAL, dict(status='passed', source=bind(Path(__file__)),
        numerical_sources=[bind(p) for p in numerical_sources()], inherited_qualifications=inherited,
        tile_rank_dense_fixtures=records, admission_truth_table=policy,
        all_five_other_global_budgets_enforced=rejected,
        source_plan_identity_witnesses=witnesses,
        original_query_functions_and_scorer_code_objects_preserved=True,
        runtime_policy='Every output repeats single, reversed and batch query witnesses, ownership, exact scalar rank witnesses and full reference-ID checks.',
        research_query_outcomes_read=False, completed_utc=now()))
    print('R25 query and scoring adapters qualified in both dimensions.', flush=True)


def validate():
    experiment.validate(); q = read(QUAL)
    assert q['status'] == 'passed' and q['source'] == bind(Path(__file__))
    for b in q['numerical_sources']: assert bind(b['path']) == b
    if REG.exists():
        r = read(REG)
        assert r['source'] == bind(Path(__file__)) and r['qualification'] == bind(QUAL)
        assert r['experiment'] == bind(experiment.MASTER)


def score(support, count, arm, method):
    validate(); c = case(support, count, arm); assert arm in experiment.ARMS and method in METHODS
    f = read(c['fit'])
    assert f['master'] == bind(experiment.MASTER) and f['reference_count'] == c['count']
    def publish(path, value):
        identity = dict(value['identity'], source_support_rows=c['support']*1000000,
            fitted_reference_count=c['count'], dimension=f['dimension'], fitting_dimension=3,
            root_hierarchy_recipe='direct512METIS with matched extruded voxels',
            training_rows_field_semantics='fitted reference rows; source support is source_support_rows')
        write(path, dict(value, identity=identity, source_support_rows=c['support']*1000000,
            evaluation_registration=bind(REG), score_adapter=bind(Path(__file__)), numerical_scorer_unchanged=True))
    function = injected(reference_score_v2.run, write=publish)
    assert function.__code__ is reference_score_v2.run.__code__
    function(c['name'], method)


def comparison_job(control, candidate, method, label):
    key = candidate['key']+'-'+label+'-'+method
    rp = ROOT/'registrations/reference-voxel-evaluation'/(key+'.json'); out = BASE/(key+'.json')
    immutable(rp, dict(control=str(score_path(control, method)), candidates={label: str(score_path(candidate, method))},
        output=str(out), parent_registration=bind(REG)))
    job('r25-'+key, [PYTHON, '-m', MODULE+'.reference_comparison', rp],
        seconds=300, threads=2, memory=6, disk=.02, outputs=[out],
        dependencies=[score_path(control, method), score_path(candidate, method)], priority=35)
    return out


def stage_map(c):
    prefix = 'r25-'+c['key']; pp = ROOT/'data/reference-only-queries'/c['name']/'complete.json'
    job(prefix+'-prepare', [PYTHON, '-m', MODULE+'.reference_queries', 'prepare', c['name']],
        seconds=300, threads=4, memory=4, disk=.03, outputs=[pp], dependencies=[c['fit'], REG, QUAL], priority=34)
    for method in METHODS:
        placement = ROOT/'placements'/c['name']/method/'dev_queries.00000000-4096.json'
        gpu = method == PRIMARY
        job(prefix+'-'+method, [PYTHON, '-m', MODULE+'.reference_queries', method, c['name']],
            gpu=gpu, seconds=180, threads=4, memory=4, disk=.01, outputs=[placement],
            dependencies=[pp], priority=57 if gpu else 34)
        sp = score_path(c, method)
        job(prefix+'-'+method+'-score', [PYTHON, '-m', MODULE+'.reference_voxel_evaluation', 'score',
            c['support'], c['count'], c['arm'], method], gpu=True, seconds=300, threads=4,
            memory=8 if c['count'] == 1000000 else 16, disk=.03, outputs=[sp], dependencies=[placement], priority=27)
        job(prefix+'-'+method+'-tile', [PYTHON, '-m', MODULE+'.tile_retrieval', sp], seconds=600, threads=4,
            memory=6 if c['count'] == 1000000 else 12, disk=.03, outputs=[tile_path(c, method)], dependencies=[sp], priority=35)
        excess = ROOT/'reports/source-excess'/c['name']/(method+'.json')
        job(prefix+'-'+method+'-excess', [PYTHON, '-m', MODULE+'.source_excess', sp, excess],
            seconds=300, threads=2, memory=4, disk=.01, outputs=[excess], dependencies=[sp], priority=35)
    population = 'ref_heldout' if c['count'] == 1000000 else 'proj_8m-prefix4000000'
    source = ROOT/'data/density/openalex-denseon'/population/'complete.json'; assert source.exists()
    dr = ROOT/'registrations/density'/(c['name']+'.json'); density = density_path(c)
    job(prefix+'-density-admit', [PYTHON, '-m', MODULE+'.density_stage', c['fit'], source, dr, density],
        seconds=120, threads=1, memory=2, disk=.01, outputs=[dr], dependencies=[c['fit'], source], priority=36)
    job(prefix+'-density', [PYTHON, '-m', MODULE+'.density_map', dr], seconds=600,
        threads=4, memory=6, disk=.01, outputs=[density], dependencies=[dr], priority=37)
    pool = ROOT/'reports/density-anchor-policy'/(c['name']+'.json')
    job(prefix+'-density-pool', [PYTHON, '-m', MODULE+'.density_pool_check', density, pool],
        seconds=120, threads=1, memory=2, disk=.01, outputs=[pool], dependencies=[density], priority=38)
    from .density_shape import output as shape
    from .map_tissue import output as tissue
    from .map_tissue_mass_v2 import output as mass
    for label, module, out, mem in [('shape', 'density_shape', shape(density), 8), ('tissue', 'map_tissue', tissue(density), 6)]:
        job(prefix+'-'+label, [PYTHON, '-m', MODULE+'.'+module, 'run', density], seconds=600, threads=4,
            memory=mem, disk=.01, outputs=[out], dependencies=[density], priority=96 if label == 'shape' else 97)
    tp = tissue(density); jid = 'map-tissue-mass-'+hashlib.sha256(str(tp).encode()).hexdigest()[:20]
    job(jid, [PYTHON, '-m', MODULE+'.map_tissue_mass_v2', 'run', tp], seconds=300, threads=2, memory=4,
        disk=.01, outputs=[mass(tp)], dependencies=[tp, ROOT/'reports/map-tissue-mass-qualification-v2.json'], priority=98)
    baseline = case(c['support'], c['count'], 'baseline')
    comparisons = [comparison_job(baseline, c, method, 'native2d') for method in METHODS]
    dp = BASE/(c['key']+'-density-comparison.json')
    job(prefix+'-density-compare', [PYTHON, '-m', MODULE+'.reference_voxel_evaluation', 'density_pair',
        c['support'], c['count'], c['arm']], seconds=600, threads=1, memory=3, disk=.01,
        outputs=[dp], dependencies=[density_path(baseline), density], priority=35)
    job(prefix+'-readout', [PYTHON, '-m', MODULE+'.reference_voxel_evaluation', 'readout',
        c['support'], c['count'], c['arm']], seconds=300, threads=2, memory=4, disk=.01,
        outputs=[c['gate']], dependencies=[*comparisons, tile_path(c, PRIMARY), tile_path(baseline, PRIMARY), dp], priority=35)


def density_pair(support, count, arm):
    validate(); c = case(support, count, arm); baseline = case(support, count, 'baseline')
    paths = [density_path(x) for x in [baseline, c]]; a, b = [read(p) for p in paths]
    assert a['source_radii'] == b['source_radii']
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


def readout(support, count, arm):
    validate(); c = case(support, count, arm); baseline = case(support, count, 'baseline')
    comparison = BASE/(c['key']+'-native2d-'+PRIMARY+'.json'); d = read(comparison)
    assert d['status'] == 'complete' and len(d['records']) == 1
    record = d['records'][0]
    assert record['score'] == bind(score_path(c, PRIMARY)) and d['control'] == bind(score_path(baseline, PRIMARY))
    groups = array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    ta = [{k: array(read(tile_path(x, PRIMARY))['arrays'][k])
        for k in ['recall', 'coverage', 'eligible_reference_count', 'budget_labels']} for x in [baseline, c]]
    for key in ['coverage', 'eligible_reference_count', 'budget_labels']:
        np.testing.assert_array_equal(ta[0][key], ta[1][key])
    delta = ta[1]['recall']-ta[0]['recall']; cis = [bootstrap(delta[:, j], groups).tolist() for j in range(6)]
    checks = gate_checks(record, cis, read(experiment.MASTER)['query_gates'])
    immutable(c['gate'], dict(status='complete', query_evaluated=True, query_gate_passed=all(checks.values()),
        registration=bind(REG), source_report=bind(c['source_report']), reference_count=c['count'],
        source_support_rows=c['support']*1000000, arm=arm, comparison=bind(comparison), primary_global=record,
        gate_components=checks, tile_differences=delta.mean(0).tolist(), tile_ci95=cis,
        loading_and_coverage_identical=True, density_comparison=bind(BASE/(c['key']+'-density-comparison.json')),
        uncertainty='2000 pointwise paired identity-family draws, conditional on these public development queries and maps. No method-selection, multiplicity or optimizer-seed adjustment.',
        source=bind(Path(__file__)), completed_utc=now()))
    print('R25 query gate', c['key'], all(checks.values()), record['differences'][0], flush=True)


def admit(support, count):
    validate(); c = experiment.paths(support, count); s = read(c['source_report'])
    assert s['registration'] == bind(experiment.MASTER) and s['status'] == 'complete'
    initial = (c['support'], c['count']) == CASES[0]
    transfer = read(BASE/'transfer-admitted.json') if not initial else None
    committed = bool(transfer and transfer['transfer_admitted'])
    if not initial: assert committed and transfer['registration'] == bind(REG)
    admitted = source_admits(s['any_source_gate_passed'], committed)
    for arm in experiment.ARMS:
        a = case(support, count, arm)
        if admitted: stage_map(a)
        else:
            immutable(a['gate'], dict(status='complete', query_evaluated=False, query_gate_passed=False,
                registration=bind(REG), source_report=bind(c['source_report']), arm=arm,
                reason='Neither initial source output passed the frozen source threshold.', completed_utc=now()))
    if admitted:
        control = case(support, count, 'pca2d'); candidate = case(support, count, 'voxel3d')
        for method in METHODS: comparison_job(control, candidate, method, 'pca2d')
        if not initial and c['support'] == 4:
            for arm in experiment.ARMS:
                for method in METHODS:
                    comparison_job(case(2, count, arm), case(4, count, arm), method, 'support2m')
    immutable(BASE/(c['tag']+'-admitted.json'), dict(status='complete', registration=bind(REG),
        source_report=bind(c['source_report']), arms=experiment.ARMS if admitted else [],
        committed_transfer=committed, source_gate_used_for_selection=initial, completed_utc=now()))
    print('R25 query admission', c['tag'], admitted, flush=True)


def stage_admission(support, count):
    c = experiment.paths(support, count)
    job('r25-'+c['tag']+'-query-admit', [PYTHON, '-m', MODULE+'.reference_voxel_evaluation', 'admit', support, count],
        seconds=300, threads=2, memory=4, disk=.3, outputs=[BASE/(c['tag']+'-admitted.json')],
        dependencies=[c['source_report'], REG, QUAL], priority=35)


def transfer_admit():
    validate(); gates = [case(2, 1000000, arm)['gate'] for arm in experiment.ARMS]
    records = [read(p) for p in gates]
    assert all(r['status'] == 'complete' and r['registration'] == bind(REG) for r in records)
    admitted = any(r['query_gate_passed'] for r in records)
    immutable(BASE/'transfer-admitted.json', dict(status='complete', registration=bind(REG),
        initial_query_gates=[bind(p) for p in gates], transfer_admitted=admitted,
        cases=CASES[1:] if admitted else [], both_outputs_retained=True,
        no_new_source_gate_for_transfer=True, completed_utc=now()))
    if admitted:
        for support, count in CASES[1:]:
            experiment.stage_case(support, count); stage_admission(support, count)
    print('R25 matched transfer admission', admitted, flush=True)


def stage():
    validate()
    immutable(REG, dict(status='registered', source=bind(Path(__file__)), qualification=bind(QUAL),
        experiment=bind(experiment.MASTER), query_methods=METHODS, primary_method=PRIMARY,
        cases=CASES, arms=experiment.ARMS, gates=read(experiment.MASTER)['query_gates'],
        source_admission='Both outputs are evaluated if either initial source proxy passes. Both outputs transfer to all three remaining cases if either initial independent-query arm passes. Transfer outcomes never change admission.',
        scorer='Original reference_score_v2 numerical code; writer only adds explicit support, reference-count and dimension axes.',
        comparisons='Each output versus matched native 2D with the same query rule; 3D versus PCA plane; support 4M versus 2M within a fixed population and output. All six budgets remain visible.',
        uncertainty='Exploratory pointwise paired intervals; no selection or multiplicity correction.',
        query_independence='Original prepare/place functions and their single, reverse and batch bitwise witnesses, rerun on each frozen map.',
        metric_followups='Density, anchor sensitivity, shape, corrected fog/collapse; existing qualified sweeps add full budget profiles, inverse budget, broad geometry and source-region agreement.',
        protected_roles_opened=False, registered_utc=now()))
    stage_admission(2, 1000000)
    job('r25-reference-voxel-transfer-admit', [PYTHON, '-m', MODULE+'.reference_voxel_evaluation', 'transfer_admit'],
        seconds=300, threads=2, memory=4, disk=.5, outputs=[BASE/'transfer-admitted.json'],
        dependencies=[case(2, 1000000, arm)['gate'] for arm in experiment.ARMS], priority=35)
    print('R25 query and conditional matched transfer registered.', flush=True)


if __name__ == '__main__':
    {'qualify': qualify, 'stage': stage, 'admit': admit, 'score': score,
     'density_pair': density_pair, 'readout': readout, 'transfer_admit': transfer_admit}[sys.argv[1]](*sys.argv[2:])
