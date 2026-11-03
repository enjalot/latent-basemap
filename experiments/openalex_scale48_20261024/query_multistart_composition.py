"""Predeclared R19 compositions, conditional on the original 4M gate.

Numerical placement, scoring and per-map gates reuse the qualified R19 code.
All ten maps remain in the roster irrespective of individual outcomes.
"""
from .common import *
from . import query_multistart as original
from . import query_multistart_v2 as repair
from . import reference_query_extension_score_v2 as scorer
from . import support_reference_transfer as support
from . import support_reference_evaluation as support_evaluation
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import ast
import inspect
import sys

MASTER=ROOT/'registrations/round19-query-multistart-composition-v1.json'
QUAL=ROOT/'reports/query-multistart-composition-qualification-v1.json'
DISPATCH=ROOT/'reports/round19-query-multistart-composition-dispatch-v1.json'
BASE=ROOT/'reports/query-multistart-composition'
GATE=original.paths(4000000)[3]


def roster():
    r7=ROOT/'registrations/round07-source-portfolio-4m-v1.json';rows=[]
    for arm,name in read(r7)['names'].items():
        if arm not in ['b0005','b0010']:continue
        rows.append(dict(key='r7-'+arm,name=name,source_support_rows=2000000,
            root_recipe='256 coarse owners subdivided to512',map_kind=arm,
            map_registration=bind(r7),query_admission=None))
    for size in [2,4]:
        c=support.paths(size,4000000)
        for kind,name in zip(['cold','occupancy','b0005','b0010'],support_evaluation.names(c)):
            rows.append(dict(key=f'support{size}m-'+kind,name=name,source_support_rows=size*1000000,
                root_recipe='direct512METIS',map_kind=kind,map_registration=bind(support_evaluation.REG),
                query_admission=str(ROOT/'reports/support-reference-query-admissions'/(name+'.json'))))
    assert len(rows)==10 and len({r['key'] for r in rows})==len({r['name'] for r in rows})==10
    return rows


def case_paths(key):
    prefix='round19-composition-'+key
    return ('4m',prefix,ROOT/'registrations'/(prefix+'-v1.json'),BASE/(key+'-gate.json'))


def stage_paths(key,n):
    return original.paths(n) if int(n)==1000000 else case_paths(key)


def case(key):
    return next(r for r in read(MASTER)['cases'] if r['key']==key)


def validate():
    repair.validate();q=read(QUAL);master=read(MASTER)
    assert q['status']=='passed' and q['source']==master['source']==bind(Path(__file__))
    assert master['qualification']==bind(QUAL)
    for b in q['bound_sources']:assert bind(b['path'])==b


def validate_case(key,rp):
    validate();reg=read(rp);row=case(key)
    assert Path(rp)==case_paths(key)[2] and reg['source']==bind(Path(__file__))
    assert reg['composition_registration']==bind(MASTER) and reg['composition_case']==row
    assert reg['parent_name']==row['name'] and reg['source_support_rows']==row['source_support_rows']
    assert reg['reference_count']==4000000 and reg['panel']=='projection-4000000'
    assert reg['gates']==read(MASTER)['gates']
    for b in reg['numerical_dependencies']:assert bind(b['path'])==b
    return reg


def adapted_stage(key,job_hook,publish):
    tree=ast.parse(inspect.getsource(original.stage));changed=0
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='name':
            assert isinstance(node.value,ast.JoinedStr)
            node.value=ast.Name(id='_composition_case_name',ctx=ast.Load());changed+=1
    assert changed==1
    namespace=dict(original.__dict__,paths=lambda n:stage_paths(key,n),job=job_hook,immutable=publish,
        _composition_case_name=case(key)['name'])
    exec(compile(ast.fix_missing_locations(tree),__file__,'exec'),namespace)
    return namespace['stage'],changed


def qualify():
    repair.validate();rows=roster()
    # Check the sole stage-AST change without requiring the future master file.
    tree=ast.parse(inspect.getsource(original.stage));assignments=[n for n in ast.walk(tree)
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='name']
    assert len(assignments)==1 and isinstance(assignments[0].value,ast.JoinedStr)
    assert injected(original.place,task=repair.task).__code__ is original.place.__code__
    assert injected(original.readout).__code__ is original.readout.__code__
    assert injected(scorer.run).__code__ is scorer.run.__code__
    producers={str(output) for p in (ROOT/'queue').glob('*.json') if not (ROOT/'queue-cancelled'/p.name).exists()
        for output in read(read(p)['job']['path'])['expected_outputs']}
    for r in rows:
        if r['query_admission']:assert r['query_admission'] in producers
        else:
            fp=ROOT/'fits'/r['name']/'fit.json';f=read(fp)
            assert f['reference_count']==4000000 and f['panel']=='projection-4000000'
            assert (ROOT/'scores'/r['name']/original.BASELINE/f['panel']/'summary.json').exists()
    assert str(original.paths(4000000)[2]) in producers
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),
        bound_sources=[bind(m.__file__) for m in [original,repair,scorer,support,support_evaluation]]+
            [bind(Path(__file__).with_name(n+'.py')) for n in ['query_multistart_core_v2','reference_comparison','tile_retrieval','source_excess']],
        stage_changes='One parent-name assignment; path/job/metadata hooks only. Original scientific gate and numerical functions remain unchanged.',
        placement_task_and_readout_code_objects_preserved=True,scorer_code_object_preserved=True,
        inclusive_bounds_qualification=bind(repair.core.QUAL),case_count=len(rows),
        all_future_query_admission_outputs_have_registered_producers=True,
        four_million_registration_has_registered_producer=True,
        no_composition_quality_outcome_read=True,completed_utc=now()))
    print('R19 composition adapter qualified for ten frozen map identities.')


def stage():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    science=original.paths(1000000)[2];r=read(science);rows=roster()
    immutable(MASTER,dict(status='registered_conditional',source=bind(Path(__file__)),qualification=bind(QUAL),
        original_registration=bind(science),original_four_million_registration=str(original.paths(4000000)[2]),
        original_four_million_gate=str(GATE),gate_available_at_registration=GATE.exists(),cases=rows,
        reference_count=4000000,reference_panel='projection-4000000',query_methods=original.METHODS,
        primary_method=original.PRIMARY,baseline=original.BASELINE,gates=r['gates'],
        admission='The original fixed-parent four-start 4M replication gate must pass. Then run every map in this roster, including both support sizes and every cold/occupancy/portfolio condition, irrespective of individual composition outcomes.',
        comparisons='Within each map, four-start versus its frozen two-sweep query-line baseline, all six budgets and unchanged gates. Four additional matched actual-support contrasts compare4M versus2M support for the primary inserter, holding reference population, rootrecipe andmapkind fixed.',
        reference_metrics='Reference coordinates remain fixed; density, shape andcorrected tissue reuse each map\'s own reports. Query broadgeometry,region agreement,sourceexcess andtilemetrics use the new query positions.',
        cost='Reuse source anchors andpreparation; report additional two/four-start shared placement work separately. No end-to-end latency claim.',
        no_reselection_by_individual_composition=True,no_automatic_eight_million=True,
        protected_roles_opened=False,registered_utc=now()))
    identifier='round19-composition-watch-registration'
    job(identifier,[PYTHON,'-m',MODULE+'.query_multistart_composition','watch'],seconds=120,threads=1,memory=2,disk=.01,
        outputs=[BASE/'watch.json'],dependencies=[MASTER,QUAL,original.paths(4000000)[2]],priority=33)
    validate_job(read(ROOT/'specs'/(identifier+'.job.json')),read(ROOT/'campaign.json'))
    print('Ten R19 composition maps frozen; all wait for the original 4M gate.')


def watch():
    validate();rp=original.paths(4000000)[2];reg=read(rp)
    if reg['status']=='closed_no_eligible_arm':
        immutable(DISPATCH,dict(status='complete',composition_admitted=False,reason='Original 1M gate failed.',
            original_registration=bind(rp),master=bind(MASTER),completed_utc=now()))
    else:
        assert reg['status']=='registered'
        job('round19-composition-dispatch',[PYTHON,'-m',MODULE+'.query_multistart_composition','dispatch'],
            seconds=120,threads=1,memory=2,disk=.02,outputs=[DISPATCH],dependencies=[GATE,MASTER,QUAL],priority=33)
    immutable(BASE/'watch.json',dict(status='complete',four_million_registration=bind(rp),master=bind(MASTER),completed_utc=now()))


def dispatch():
    validate();gate=read(GATE);assert gate['status']=='complete'
    assert gate['registration']==bind(original.paths(4000000)[2])
    admitted=gate.get('four_million_replication_gate',False)
    if admitted:
        outputs=[]
        for row in read(MASTER)['cases']:
            key=row['key'];out=BASE/(key+'-installed.json');outputs.append(out)
            dependencies=[MASTER,QUAL,GATE]
            if row['query_admission']:dependencies.append(row['query_admission'])
            job('round19-composition-install-'+key,[PYTHON,'-m',MODULE+'.query_multistart_composition','install',key],
                seconds=120,threads=1,memory=2,disk=.01,outputs=[out],dependencies=dependencies,priority=34)
        job('round19-composition-aggregate-admit',[PYTHON,'-m',MODULE+'.query_multistart_composition','aggregate_admit'],
            seconds=120,threads=1,memory=2,disk=.01,outputs=[BASE/'aggregate-admitted.json'],dependencies=outputs,priority=35)
    immutable(DISPATCH,dict(status='complete',composition_admitted=bool(admitted),original_gate=bind(GATE),
        master=bind(MASTER),cases=read(MASTER)['cases'] if admitted else [],completed_utc=now()))


def install(key):
    validate();row=case(key);assert read(GATE)['four_million_replication_gate']
    if row['query_admission']:
        a=read(row['query_admission']);assert a['status']=='complete'
        assert a['fit']==bind(ROOT/'fits'/row['name']/'fit.json')
    baseline=ROOT/'scores'/row['name']/original.BASELINE/'projection-4000000/summary.json'
    identifier='round19-composition-stage-'+key
    job(identifier,[PYTHON,'-m',MODULE+'.query_multistart_composition','stage_case',key],
        seconds=180,threads=1,memory=2,disk=.02,outputs=[case_paths(key)[2],BASE/(key+'-staged.json')],
        dependencies=[baseline,MASTER,QUAL,GATE],priority=35)
    immutable(BASE/(key+'-installed.json'),dict(status='complete',case=row,master=bind(MASTER),completed_utc=now()))


def stage_case(key):
    validate();row=case(key);assert read(GATE)['four_million_replication_gate']
    fit=read(ROOT/'fits'/row['name']/'fit.json');partition=read(fit['partition']['path'])
    assert fit['reference_count']==4000000 and fit['panel']=='projection-4000000'
    if row['root_recipe']=='direct512METIS':assert partition['source_support_rows']==row['source_support_rows']
    def publish(path,value):
        if Path(path)==case_paths(key)[2]:
            value=dict(value,source=bind(Path(__file__)),source_support_rows=row['source_support_rows'],
                root_recipe=row['root_recipe'],composition_case=row,composition_registration=bind(MASTER),
                original_four_million_gate=bind(GATE),original_numeric_orchestration=bind(original.__file__),
                transfer='Prespecified composition; report every outcome. No individual result reselects other maps or triggers8M.')
        immutable(path,value)
    def submit(identifier,argv,**kwargs):
        argv=list(map(str,argv))
        if argv[2]==MODULE+'.query_multistart':
            assert argv[3] in ['place','readout'];argv[2]=MODULE+'.query_multistart_composition';argv[4]=key
        elif argv[2]==MODULE+'.reference_query_extension_score_v2':
            argv=[PYTHON,'-m',MODULE+'.query_multistart_composition','score',key,argv[-1]]
        kwargs['dependencies']=[*kwargs['dependencies'],MASTER,QUAL]
        job(identifier,argv,**kwargs)
    function,changed=adapted_stage(key,submit,publish);assert changed==1;function(4000000)
    immutable(BASE/(key+'-staged.json'),dict(status='complete',registration=bind(case_paths(key)[2]),
        case=row,master=bind(MASTER),completed_utc=now()))


def place(key):
    def publish(path,value):
        value=dict(value,composition_registration=bind(MASTER),composition_case=case(key),composition_adapter=bind(Path(__file__)))
        repair.publish(path,value)
    function=injected(original.place,paths=lambda n:case_paths(key),validate=lambda rp:validate_case(key,rp),
        task=repair.task,write=publish)
    assert function.__code__ is original.place.__code__;function(4000000)


def score(key,method):
    reg=validate_case(key,case_paths(key)[2]);row=case(key);name=row['name']
    p=read(ROOT/'placements'/name/method/'dev_queries.00000000-4096.json')
    assert p['implementation_admission']==bind(repair.REG) and p['qualification']==bind(repair.core.QUAL)
    assert p['composition_registration']==bind(MASTER) and p['composition_adapter']==bind(Path(__file__))
    def publish(path,value):
        identity=dict(value['identity'],source_support_rows=row['source_support_rows'],fitted_reference_count=4000000,
            root_hierarchy_recipe=row['root_recipe'],training_rows_field_semantics='fitted reference rows; source support is source_support_rows')
        write(path,dict(value,identity=identity,source_support_rows=row['source_support_rows'],
            composition_registration=bind(MASTER),composition_case=row,score_adapter=bind(Path(__file__)),numerical_scorer_unchanged=True))
    function=injected(scorer.run,write=publish);assert function.__code__ is scorer.run.__code__
    function(str(case_paths(key)[2]),name,method)


def readout(key):
    def publish(path,value):
        value=dict(value);value['composition_gate_passed']=value.pop('four_million_replication_gate')
        value.update(composition_registration=bind(MASTER),composition_case=case(key),
            composition_adapter=bind(Path(__file__)),individual_gate_does_not_select_other_maps=True)
        immutable(path,value)
    function=injected(original.readout,paths=lambda n:case_paths(key),validate=lambda rp:validate_case(key,rp),immutable=publish)
    assert function.__code__ is original.readout.__code__;function(4000000)


def aggregate_admit():
    validate();outputs=[BASE/(row['key']+'-staged.json') for row in read(MASTER)['cases']]
    job('round19-composition-aggregate-install',[PYTHON,'-m',MODULE+'.query_multistart_composition','aggregate_install'],
        seconds=120,threads=1,memory=2,disk=.02,outputs=[BASE/'aggregate-installed.json'],dependencies=outputs,priority=35)
    immutable(BASE/'aggregate-admitted.json',dict(status='complete',master=bind(MASTER),completed_utc=now()))


def aggregate_install():
    validate();comparisons=[]
    for kind in ['cold','occupancy','b0005','b0010']:
        a,b=[case('support'+str(n)+'m-'+kind) for n in [2,4]]
        scores=[ROOT/'scores'/r['name']/original.PRIMARY/'projection-4000000/summary.json' for r in [a,b]]
        rp=ROOT/'registrations'/('round19-composition-support-'+kind+'-v1.json');out=BASE/('support-'+kind+'.json')
        immutable(rp,dict(control=str(scores[0]),candidates=dict(support4m=str(scores[1])),output=str(out),parent_registration=bind(MASTER)))
        job('round19-composition-support-'+kind,[PYTHON,'-m',MODULE+'.reference_comparison',rp],
            seconds=300,threads=2,memory=6,disk=.02,outputs=[out],dependencies=[rp,*scores],priority=36)
        comparisons.append(out)
    readouts=[case_paths(r['key'])[3] for r in read(MASTER)['cases']]
    job('round19-composition-summary',[PYTHON,'-m',MODULE+'.query_multistart_composition','aggregate'],
        seconds=120,threads=1,memory=2,disk=.02,outputs=[BASE/'complete.json'],dependencies=[*comparisons,*readouts],priority=37)
    immutable(BASE/'aggregate-installed.json',dict(status='complete',master=bind(MASTER),support_comparisons=list(map(str,comparisons)),completed_utc=now()))


def aggregate():
    validate();rows=[]
    for row in read(MASTER)['cases']:
        path=case_paths(row['key'])[3];d=read(path)
        assert d['status']=='complete' and d['composition_registration']==bind(MASTER)
        rows.append(dict(case=row,readout=bind(path),gate_passed=d['composition_gate_passed'],primary=d['primary_global']))
    contrasts=[bind(BASE/('support-'+kind+'.json')) for kind in ['cold','occupancy','b0005','b0010']]
    immutable(BASE/'complete.json',dict(status='complete',master=bind(MASTER),records=rows,matched_support_comparisons=contrasts,
        all_ten_maps_retained=True,no_individual_reselection=True,source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':
    {'qualify':qualify,'stage':stage,'watch':watch,'dispatch':dispatch,'install':install,'stage_case':stage_case,
        'place':place,'score':score,'readout':readout,'aggregate_admit':aggregate_admit,
        'aggregate_install':aggregate_install,'aggregate':aggregate}[sys.argv[1]](*sys.argv[2:])
