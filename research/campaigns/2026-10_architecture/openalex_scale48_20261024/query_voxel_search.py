"""R26: exact independent-query search inside matched 2D and 3D owners."""
from .common import *
from . import query_voxel_search_core as core
from . import qualify_query_voxel_search as core_qualification
from . import reference_geometry as geometry
from . import query_lines as lines
from . import query_multistart as starts
from . import reference_query_extension_score_v2 as scorer
from . import reference_voxel_evaluation as voxel
from . import reference_voxel_admission_v2 as voxel_admission
from . import reference_voxel_refit as reference
from . import reference_queries
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from experiments.openalex_windows_20261024.scale_readout import array
from experiments.benchmark_20261019.review_development_reports import bootstrap
import ast
import inspect
import numpy as np
import sys


MASTER = ROOT/'registrations/round26-query-voxel-search-v1.json'
QUAL = ROOT/'reports/query-voxel-orchestration-qualification-v1.json'
BASE = ROOT/'reports/query-voxel-search'
GEOMETRY = 'queryndgeometry_source15_r1'
LINES = ['queryndlines8_s1', 'queryndlines8_s2']
METHODS = ['queryndmultistart_ff2_s2', 'queryndmultistart_ff4_s2']
PRIMARY = METHODS[-1]
ARMS = ['baseline', 'voxel3d', 'pca2d']
TRANSFER = BASE/'transfer-admitted.json'


def case(support, count, arm):
    c = voxel.case(support,count,arm)
    c.update(registration=ROOT/'registrations/query-voxel-search'/(c['key']+'.json'),
        line_registration=ROOT/'registrations/query-voxel-search'/(c['key']+'-lines.json'),
        gate=BASE/(c['key']+'-gate.json'))
    return c


def placement(c, method):
    return ROOT/'placements'/c['name']/method/'dev_queries.00000000-4096.json'


def validate():
    q = read(QUAL); r = read(MASTER)
    assert q['status'] == 'passed' and q['source'] == r['source'] == bind(Path(__file__))
    assert r['qualification'] == bind(QUAL) and q['core_qualification'] == bind(core_qualification.QUAL)
    for b in q['bound_sources']: assert bind(b['path']) == b
    cq = read(core_qualification.QUAL); assert cq['status'] == 'passed' and cq['core'] == bind(core.__file__)
    for b in cq['bound_sources']: assert bind(b['path']) == b


def validate_case(rp):
    validate(); r = read(rp)
    assert r['master'] == bind(MASTER) and r['qualification'] == bind(core_qualification.QUAL)
    assert r['parent_fit'] == bind(ROOT/'fits'/r['parent_name']/'fit.json')
    return r


def context(name):
    old_rp,old_reg,fp,fit,p,world,anchors = reference_queries.context(name)
    support = int(p['source_support_rows']//1000000); count = fit['reference_count']
    matches = [case(support,count,a) for a in ARMS if case(support,count,a)['name'] == name]
    assert len(matches) == 1; c = matches[0]; reg = validate_case(c['registration'])
    return c['registration'],reg,fp,fit,p,world,anchors


def publish(path, value):
    path = Path(path)
    if path.name == 'dev_queries.00000000-4096.json':
        value = dict(value, inherited_qualification=value.get('qualification'),
            qualification=bind(core_qualification.QUAL), core=bind(core.__file__),
            orchestration_qualification=bind(QUAL), research_registration=bind(MASTER),
            source=bind(Path(__file__)),
            direction_policy='2D original eight rotating planar lines; 3D eight golden-angle hemisphere lines with a fixed second-sweep phase. Both are bidirectional.',
            density_shape_and_tissue_reference_arrays_unchanged=True)
        # Where a matched 2D predecessor exists, replay every query coordinate.
        old_method = {GEOMETRY:'querygeometry_source15_r1', LINES[0]:'querylines8_s1',
            LINES[1]:'querylines8_s2', METHODS[0]:'querymultistart_ff2_s2', METHODS[1]:'querymultistart_ff4_s2'}[value['method']]
        prior = path.parent.parent/old_method/path.name
        fit = read(value['fit']['path'])
        if fit['dimension'] == 2 and prior.exists():
            previous = read(prior); assert previous['fit'] == value['fit']
            np.testing.assert_array_equal(array(previous['coordinates']),array(value['coordinates']))
            value['two_dimensional_existing_placement_bitwise_replay'] = bind(prior)
    write(path,value)


def adapted_geometry():
    tree = ast.parse(inspect.getsource(geometry.run)); changes = 0
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and node.value == 'querygeometry_source15_r1':
            node.value = GEOMETRY; changes += 1
    assert changes == 1
    ns = dict(geometry.__dict__, context=context, scores=core.scores, full_scores=core.full_scores,
        write=publish, __file__=__file__)
    exec(compile(ast.fix_missing_locations(tree),__file__,'exec'),ns)
    return ns['run'],dict(method_literal_replacements=changes,proposals_code_object_preserved=True)


def line_task(args):
    return injected(lines.task,improve=core.improve)(args)


def multi_task(args):
    return injected(starts.task,optimize=core.optimize)(args)


def adapted_lines():
    tree = ast.parse(inspect.getsource(lines.run)); methods = 0; dimensions = 0; cores = 0
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and node.value == 'querygeometry_source15_r1':
            node.value = GEOMETRY; methods += 1
        if isinstance(node,ast.Constant) and node.value == 'query_lines_core.py':
            node.value = 'query_voxel_search_core.py'; cores += 1
        if isinstance(node,ast.Tuple) and ast.unparse(node) == '(4096, 2, 2)':
            node.elts[-1] = ast.parse("fit['dimension']",mode='eval').body; dimensions += 1
    assert (methods,dimensions,cores) == (1,1,2)
    ns = dict(lines.__dict__, task=line_task, full_scores=core.full_scores, write=publish, __file__=__file__)
    exec(compile(ast.fix_missing_locations(tree),__file__,'exec'),ns)
    return ns['run'],dict(method_literals=methods,coordinate_shape_axes=dimensions,core_identity_literals=cores)


def adapted_multi(c):
    tree = ast.parse(inspect.getsource(starts.place)); dimensions = 0
    for node in ast.walk(tree):
        if isinstance(node,ast.Tuple) and ast.unparse(node) == '(4096, 2, 2)':
            node.elts[-1] = ast.parse("fit['dimension']",mode='eval').body; dimensions += 1
    assert dimensions == 1
    ns = dict(starts.__dict__, paths=lambda n:(c['key'],'r26-'+c['key'],c['registration'],c['gate']),
        validate=validate_case, task=multi_task, full_scores=core.full_scores, BASELINE=LINES[-1],
        METHODS=METHODS, QUAL=core_qualification.QUAL, write=publish, __file__=__file__)
    exec(compile(ast.fix_missing_locations(tree),__file__,'exec'),ns)
    return ns['place'],dict(coordinate_shape_axes=dimensions,task_orchestration_code_object_preserved=True)


def place(support,count,arm,phase):
    validate(); c = case(support,count,arm)
    if phase == 'geometry': adapted_geometry()[0](c['name'])
    elif phase == 'lines': adapted_lines()[0](c['line_registration'])
    else:
        assert phase == 'multi'; adapted_multi(c)[0](c['count'])


def score(support,count,arm,method):
    validate(); assert method in METHODS
    c = case(support,count,arm); f = read(c['fit'])
    def annotated_write(path,value):
        identity = dict(value['identity'],source_support_rows=c['support']*1000000,
            fitted_reference_count=c['count'],dimension=f['dimension'],
            fitting_dimension=2 if arm == 'baseline' else 3,
            root_hierarchy_recipe='direct512METIS with matched extruded voxels',
            training_rows_field_semantics='Fitted reference rows; actual source support is source_support_rows.')
        write(path,dict(value,identity=identity,source_support_rows=c['support']*1000000,
            research_registration=bind(MASTER),score_adapter=bind(Path(__file__)),numerical_scorer_unchanged=True))
    function = injected(scorer.run,write=annotated_write)
    assert function.__code__ is scorer.run.__code__
    function(c['registration'],c['name'],method)


def comparison(c, label, control, candidate):
    rp = ROOT/'registrations/query-voxel-search'/(c['key']+'-'+label+'.json')
    out = BASE/(c['key']+'-'+label+'.json')
    immutable(rp,dict(control=str(control),candidates={c['key']:str(candidate)},output=str(out),master=bind(MASTER)))
    job('r26-'+c['key']+'-'+label,[PYTHON,'-m',MODULE+'.reference_comparison',rp],
        seconds=300,threads=2,memory=6,disk=.02,outputs=[out],dependencies=[control,candidate],priority=35)
    return out


def r25_prerequisites(c):
    """Reuse the exact R25 query/metric jobs without changing its old gate."""
    assert c['arm'] in reference.ARMS
    function,_ = voxel_admission.adapted_stage_map()
    def selected_job(identifier,argv,**kwargs):
        if identifier == 'r25-'+c['key']+'-readout': return
        return voxel_admission.annotated_job(identifier,argv,**kwargs)
    # The comparisons belong to R26's registration; do not write R25's gates
    # or inline comparison registrations on the authority of a new query rule.
    adapted = injected(function,job=selected_job,comparison_job=lambda *args:Path('/unused-r26-comparison'))
    adapted(c)


def case_staged(support,count):
    return BASE/f'support{int(support)}m-reference{int(count)//1000000}m-staged.json'


def stage_case(support,count):
    validate(); support,count = int(support),int(count)
    initial = (support,count) == reference.CASES[0]
    if not initial: assert read(TRANSFER)['transfer_admitted']
    source = read(reference.paths(support,count)['source_report'])
    assert source['status'] == 'complete'
    if initial: assert source['any_source_gate_passed']
    for arm in ARMS:
        c = case(support,count,arm); f = read(c['fit'])
        assert f['reference_count'] == count and f['dimension'] == (3 if arm == 'voxel3d' else 2)
        assert read(f['partition']['path'])['source_support_rows'] == support*1000000
        if arm != 'baseline': r25_prerequisites(c)
        common = dict(status='registered',parent_name=c['name'],parent_fit=bind(c['fit']),
            qualification=bind(core_qualification.QUAL),master=bind(MASTER),panel=c['panel'],
            source_support_rows=support*1000000,reference_count=count,dimension=f['dimension'],
            source=bind(Path(__file__)),registered_utc=now())
        immutable(c['registration'],dict(common,query_methods=[GEOMETRY,*METHODS],baseline=LINES[-1]))
        immutable(c['line_registration'],dict(common,query_methods=LINES))
        prefix = 'r26-'+c['key']
        job(prefix+'-geometry',[PYTHON,'-m',MODULE+'.query_voxel_search','place',support,count,arm,'geometry'],
            seconds=300,threads=4,memory=4,disk=.01,outputs=[placement(c,GEOMETRY)],
            dependencies=[c['registration'],QUAL,placement(c,'micro_source10'),placement(c,'queryfermi_source10')],priority=38)
        job(prefix+'-lines',[PYTHON,'-m',MODULE+'.query_voxel_search','place',support,count,arm,'lines'],
            seconds=600,threads=4,memory=6,disk=.02,outputs=[placement(c,m) for m in LINES],
            dependencies=[c['line_registration'],placement(c,GEOMETRY),QUAL],priority=38)
        job(prefix+'-multi',[PYTHON,'-m',MODULE+'.query_voxel_search','place',support,count,arm,'multi'],
            seconds=600,threads=4,memory=6,disk=.03,outputs=[placement(c,m) for m in METHODS],
            dependencies=[c['registration'],placement(c,LINES[-1]),QUAL],priority=38)
        for method in METHODS:
            sp = voxel.score_path(c,method); tp = voxel.tile_path(c,method)
            job(prefix+'-'+method+'-score',[PYTHON,'-m',MODULE+'.query_voxel_search','score',support,count,arm,method],
                gpu=True,seconds=300,threads=4,memory=8 if count == 1000000 else 16,disk=.03,
                outputs=[sp],dependencies=[placement(c,method)],priority=27)
            job(prefix+'-'+method+'-tile',[PYTHON,'-m',MODULE+'.tile_retrieval',sp],
                seconds=600,threads=4,memory=6 if count == 1000000 else 12,disk=.03,outputs=[tp],dependencies=[sp],priority=35)
            excess = ROOT/'reports/source-excess'/c['name']/(method+'.json')
            job(prefix+'-'+method+'-excess',[PYTHON,'-m',MODULE+'.source_excess',sp,excess],
                seconds=300,threads=2,memory=4,disk=.01,outputs=[excess],dependencies=[sp],priority=35)
        deps = []
        for method in METHODS:
            deps.append(comparison(c,'vs-fermi-'+method,voxel.score_path(c,voxel.PRIMARY),voxel.score_path(c,method)))
        deps.append(comparison(c,'ff4-vs-ff2',voxel.score_path(c,METHODS[0]),voxel.score_path(c,PRIMARY)))
        if arm != 'baseline':
            b = case(support,count,'baseline')
            deps.append(comparison(c,'native2d-ff4',voxel.score_path(b,PRIMARY),voxel.score_path(c,PRIMARY)))
            deps.append(voxel.tile_path(b,PRIMARY))
        deps += [voxel.tile_path(c,voxel.PRIMARY),*[voxel.tile_path(c,m) for m in METHODS]]
        job(prefix+'-readout',[PYTHON,'-m',MODULE+'.query_voxel_search','readout',support,count,arm],
            seconds=300,threads=2,memory=4,disk=.02,outputs=[c['gate']],dependencies=deps,priority=35)
    immutable(case_staged(support,count),dict(status='complete',master=bind(MASTER),source_report=bind(reference.paths(support,count)['source_report']),
        arms=ARMS,independent_query_methods=METHODS,no_new_source_proxy_selection=not initial,completed_utc=now()))


def paired_tile(control, candidate, groups):
    left,right = [read(p) for p in [control,candidate]]
    a,b = [{k:array(r['arrays'][k]) for k in ['recall','coverage','eligible_reference_count','budget_labels']} for r in [left,right]]
    for key in ['coverage','eligible_reference_count','budget_labels']: np.testing.assert_array_equal(a[key],b[key])
    delta = b['recall']-a['recall']
    return dict(control=bind(control),candidate=bind(candidate),differences=delta.mean(0).tolist(),
        ci95=[bootstrap(delta[:,j],groups).tolist() for j in range(6)],loading_and_coverage_identical=True)


def readout(support,count,arm):
    validate(); c = case(support,count,arm)
    groups = array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    cp = BASE/(c['key']+'-vs-fermi-'+PRIMARY+'.json'); comp = read(cp)
    assert comp['control'] == bind(voxel.score_path(c,voxel.PRIMARY))
    record = comp['records'][0]; assert record['score'] == bind(voxel.score_path(c,PRIMARY))
    own = paired_tile(voxel.tile_path(c,voxel.PRIMARY),voxel.tile_path(c,PRIMARY),groups)
    checks = dict(within_map=voxel.gate_checks(record,own['ci95'],read(MASTER)['gates']))
    other = None; dimension = None
    if arm != 'baseline':
        baseline = case(support,count,'baseline'); dp = BASE/(c['key']+'-native2d-ff4.json'); other = read(dp)
        assert other['control'] == bind(voxel.score_path(baseline,PRIMARY))
        assert other['records'][0]['score'] == bind(voxel.score_path(c,PRIMARY))
        dimension = paired_tile(voxel.tile_path(baseline,PRIMARY),voxel.tile_path(c,PRIMARY),groups)
        checks['matched_native2d'] = voxel.gate_checks(other['records'][0],dimension['ci95'],read(MASTER)['gates'])
    passed = all(all(v.values()) for v in checks.values())
    immutable(c['gate'],dict(status='complete',registration=bind(MASTER),case_registration=bind(c['registration']),
        source_support_rows=c['support']*1000000,reference_count=c['count'],arm=arm,primary_method=PRIMARY,
        query_gate_passed=passed,gate_components=checks,within_map_global=record,within_map_tile=own,
        matched_native2d_global=None if other is None else other['records'][0],matched_native2d_tile=dimension,
        source_coverage_and_loading_unchanged=True,reference_density_unchanged_from_own_frozen_map=True,
        density_report=str(voxel.density_path(c)),
        uncertainty='Exploratory pointwise paired identity-family intervals; no fit-seed, multiplicity or adaptive-selection correction.',
        source=bind(Path(__file__)),completed_utc=now()))
    print('R26 query gate',c['key'],passed,record['differences'][0],flush=True)


def transfer():
    validate(); c = case(2,1000000,'voxel3d'); d = read(c['gate'])
    assert d['registration'] == bind(MASTER)
    admitted = d['query_gate_passed']
    immutable(TRANSFER,dict(status='complete',registration=bind(MASTER),primary_initial_gate=bind(c['gate']),
        transfer_admitted=admitted,cases=reference.CASES[1:] if admitted else [],
        native2d_and_pca_controls_retained=True,original_R25_gate_not_overridden=True,
        authorization='A passing new independent-query rule separately admits the identical reference-fit recipe; the old R25 gate and its outcomes remain unchanged.',
        completed_utc=now()))
    if admitted:
        staged = [case_staged(2,1000000)]
        for support,count in reference.CASES[1:]:
            reference.stage_case(support,count)
            c = case(support,count,'baseline'); output = case_staged(support,count); staged.append(output)
            dependencies = [reference.paths(support,count)['source_report'],
                ROOT/'reports/support-reference-query-admissions'/(c['name']+'.json'),TRANSFER]
            job(f'r26-support{support}m-reference{count//1000000}m-stage',
                [PYTHON,'-m',MODULE+'.query_voxel_search','stage_case',support,count],seconds=300,threads=2,
                memory=4,disk=.3,outputs=[output],dependencies=dependencies,priority=35)
        job('r26-support-comparisons-admit',[PYTHON,'-m',MODULE+'.query_voxel_search','support_comparisons'],
            seconds=120,threads=1,memory=2,disk=.02,outputs=[BASE/'support-comparisons-staged.json'],dependencies=staged,priority=35)
    print('R26 matched transfer',admitted,flush=True)


def support_comparisons():
    validate(); assert read(TRANSFER)['transfer_admitted']; outputs = []
    for count in [1000000,4000000]:
        for arm in ARMS:
            a,b = case(2,count,arm),case(4,count,arm)
            outputs.append(str(comparison(b,'vs-support2m-ff4',voxel.score_path(a,PRIMARY),voxel.score_path(b,PRIMARY))))
    immutable(BASE/'support-comparisons-staged.json',dict(status='complete',registration=bind(MASTER),outputs=outputs,
        populations_never_pooled_for_a_scaling_exponent=True,completed_utc=now()))


def qualify():
    q = read(core_qualification.QUAL); assert q['status'] == 'passed' and q['core'] == bind(core.__file__)
    assert read(voxel.QUAL)['status'] == 'passed'
    proofs = dict(geometry=adapted_geometry()[1],lines=adapted_lines()[1],multi=adapted_multi(case(2,1000000,'voxel3d'))[1])
    assert injected(lines.task,improve=core.improve).__code__ is lines.task.__code__
    assert injected(starts.task,optimize=core.optimize).__code__ is starts.task.__code__
    assert injected(scorer.run,write=lambda *a:None).__code__ is scorer.run.__code__
    # Geometry's centroid proposals and clipping are already dimension-generic.
    fixtures = []
    for dimension in [2,3]:
        rng = np.random.default_rng(26026); points = rng.uniform(.05,.95,(96,dimension)); positive = points[:15]
        initial = positive[0]; optimized = initial.copy()
        positions = geometry.proposals(positive,initial,optimized,np.zeros(dimension),np.ones(dimension),.1)
        from scipy.spatial import cKDTree
        np.testing.assert_array_equal(core.scores(cKDTree(points),points,positions,positive),core.full_scores(points,positions,positive))
        assert len(positions) == 577 and (np.linalg.norm(positions-initial,axis=1)<=.1+1e-10).all()
        fixtures.append(dict(dimension=dimension,all_577_proposals_dense_replayed=True))
    sources = [bind(m.__file__) for m in [core,core_qualification,geometry,lines,starts,scorer,voxel,voxel_admission,reference,reference_queries]]
    sources += [bind(Path(__file__).with_name(n+'.py')) for n in ['reference_comparison','tile_retrieval','source_excess']]
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),core_qualification=bind(core_qualification.QUAL),
        bound_sources=sources,adapter_proofs=proofs,geometry_fixtures=fixtures,
        inherited_2d3d_global_tile_and_fractional_tie_qualification=bind(voxel.QUAL),
        line_task_multistart_task_and_scorer_code_objects_preserved=True,
        existing_2d_query_coordinates_will_be_replayed_when_available=True,
        preparation_and_all_dimension_dependent_arrays_recomputed_per_map=True,
        no_reference_coordinate_or_owner_change=True,qualification_only_no_research_query_outcomes_read=True,
        completed_utc=now()))
    print('R26 orchestration qualified: dimension shapes and source-proxy hooks; unchanged exact global/tile metrics.',flush=True)


def stage():
    q = read(QUAL); assert q['status'] == 'passed' and q['source'] == bind(Path(__file__))
    initial = reference.paths(2,1000000); s = read(initial['source_report']); assert s['any_source_gate_passed']
    for arm in ARMS: assert not voxel.score_path(case(2,1000000,arm),PRIMARY).exists()
    immutable(MASTER,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),
        core_qualification=bind(core_qualification.QUAL),initial_source_evidence=bind(initial['source_report']),
        prior_reference_experiment=bind(reference.MASTER),arms=ARMS,primary_arm='voxel3d',
        query_methods=METHODS,primary_method=PRIMARY,geometry_method=GEOMETRY,line_methods=LINES,
        initial_case=[2,1000000],conditional_cases=reference.CASES[1:],gates=read(reference.MASTER)['query_gates'],
        unusual_related_literature=dict(title='Spherical Fibonacci mapping',authors='Keinert, Innmann, Sänger and Stamminger',year=2015,
            url='https://cris.fau.de/publications/116802224/?lang=en_GB',
            adaptation='Borrow golden-angle sphere sampling from computer graphics for eight deterministic bidirectional search lines in a voxel. Use equal-area hemisphere heights and a fixed half-step azimuth shift in the second sweep. The inverse mapping algorithm and any convergence guarantee are not claimed.'),
        query_policy='Same source15 centroid candidates, two bounded line sweeps, and two/four farthest-first source-anchor restarts. Exact full-owner source-proxy improvement selects points. All queries remain independent; reference coordinates and owner IDs stay frozen.',
        dimensional_control='2D uses its original eight rotating planar directions and replays existing placements when available. 3D uses eight hemisphere directions. Direction count, per-line candidate cap, sweeps and restarts match; solver geometry differs explicitly.',
        transfer_policy='Only the initial 3D four-start arm can admit the remaining three support/reference cases. It must pass the original all-six-budget guards both versus its own Fermi insertion and versus native2D with the same full search pipeline. Preserve native2D and PCA controls at every admitted case. No new source-proxy reselection.',
        metrics='All six global/tile recall and FFR budgets, source excess, loading, coverage, tails/cohorts, inverse budgets, broad geometry, purity and incremental search work. Reuse each frozen reference map\'s own density, sensitivity, shape and corrected tissue diagnostics.',
        reference_populations='1M heldout and 4M projection references are distinct populations; do not fit a reference-count exponent between them. Match support comparisons within each population.',
        no_automatic_8m=True,protected_roles_opened=False,registered_utc=now()))
    validate()
    baseline = case(2,1000000,'baseline')
    job('r26-support2m-reference1m-stage',[PYTHON,'-m',MODULE+'.query_voxel_search','stage_case',2,1000000],
        seconds=300,threads=2,memory=4,disk=.3,outputs=[case_staged(2,1000000)],
        dependencies=[MASTER,QUAL,initial['source_report'],ROOT/'reports/support-reference-query-admissions'/(baseline['name']+'.json')],priority=35)
    # The watcher registers the gate-dependent job only after its producer exists.
    job('r26-transfer-watch',[PYTHON,'-m',MODULE+'.query_voxel_search','watch'],seconds=120,threads=1,memory=2,disk=.01,
        outputs=[BASE/'transfer-watch.json'],dependencies=[case_staged(2,1000000)],priority=35)
    print('R26 registered: 1M matched 2D/3D independent-query search, conditional actual-support transfer.',flush=True)


def watch():
    validate(); c = case(2,1000000,'voxel3d')
    job('r26-transfer-admit',[PYTHON,'-m',MODULE+'.query_voxel_search','transfer'],seconds=300,threads=2,
        memory=4,disk=.3,outputs=[TRANSFER],dependencies=[c['gate'],MASTER,QUAL],priority=35)
    immutable(BASE/'transfer-watch.json',dict(status='complete',registration=bind(MASTER),gate=str(c['gate']),completed_utc=now()))


if __name__ == '__main__':
    {'qualify':qualify,'stage':stage,'stage_case':stage_case,'place':place,'score':score,
     'readout':readout,'transfer':transfer,'support_comparisons':support_comparisons,'watch':watch}[sys.argv[1]](*sys.argv[2:])
