"""Frozen R19 inserter on every completed R13/R17 actual-support window."""
from .common import *
from . import query_multistart_composition as prior
from . import query_multistart as original
from . import window_support_transfer as windows
from . import support_reference_transfer as matched
from .queue_phase_v11 import injected
from .stage_benchmarks import job as submit_job
from .scheduler_phase_v3 import validate as validate_job
import sys

MASTER=ROOT/'registrations/round19-window-compositions-v1.json'
QUAL=ROOT/'reports/query-multistart-window-composition-qualification-v1.json'
BASE=ROOT/'reports/query-multistart-window-composition'
GATE=prior.GATE


def roster():
    rows=[]
    for support in [2,4]:
        for mode in windows.MODES:
            c=windows.context(mode,support);e=read(c['evaluation'])
            arm=mode+'-b0010';assert list(e['names'])==[arm]
            assert e['selections'][arm]==dict(mode=mode,source_arm='b0010') and e['arms'][arm]==.001
            name=e['names'][arm];fit=ROOT/'fits'/name/'fit.json';f=read(fit)
            assert f['reference_count']==4000000 and not f['query_interactions']
            p=read(f['partition']['path']);assert p['source_support_rows']==support*1000000
            rows.append(dict(key=f'support{support}m-{mode}',name=name,source_support_rows=support*1000000,
                root_recipe='direct512METIS',map_kind=mode,budget_arm='b0010',
                map_registration=bind(c['evaluation']),query_admission=None,
                existing_window_gate=bind(ROOT/'reports'/(windows.report_prefix(c,original.BASELINE)+'-gate-v1.json'))))
    assert len(rows)==4 and len({r['name'] for r in rows})==4
    return rows


def case(key):
    rows=read(MASTER)['cases'] if MASTER.exists() else roster()
    return next(r for r in rows if r['key']==key)


def case_paths(key):
    prefix='r19-window-'+key
    return '4m',prefix,ROOT/'registrations'/(prefix+'-v1.json'),BASE/(key+'-gate.json')


def stage_paths(key,n):
    return original.paths(n) if int(n)==1000000 else case_paths(key)


def validate():
    prior.validate();q=read(QUAL);r=read(MASTER)
    assert q['status']=='passed' and q['source']==r['source']==bind(Path(__file__))
    assert r['qualification']==bind(QUAL) and r['cases']==roster()
    for b in q['bound_sources']:assert bind(b['path'])==b
    assert r['gates']==read(original.paths(1000000)[2])['gates']


def validate_case(key,rp):
    return injected(prior.validate_case,validate=validate,case=case,case_paths=case_paths,
        MASTER=MASTER,__file__=__file__)(key,rp)


def adapted_stage(key,job_hook,publish):
    return injected(prior.adapted_stage,case=case,stage_paths=stage_paths,__file__=__file__)(key,job_hook,publish)


def route_job(identifier,argv,**kwargs):
    argv=list(map(str,argv))
    if argv[2]==MODULE+'.query_multistart_composition':argv[2]=MODULE+'.query_multistart_window_composition'
    return submit_job(identifier,argv,**kwargs)


def adapted(function,**extra):
    return injected(function,MASTER=MASTER,QUAL=QUAL,BASE=BASE,GATE=GATE,
        case=case,case_paths=case_paths,stage_paths=stage_paths,validate=validate,
        validate_case=validate_case,adapted_stage=adapted_stage,job=route_job,__file__=__file__,**extra)


def stage_case(key):adapted(prior.stage_case)(key)
def place(key):adapted(prior.place)(key)
def score(key,method):adapted(prior.score)(key,method)
def readout(key):adapted(prior.readout)(key)


def score_path(name):return ROOT/'scores'/name/original.PRIMARY/'projection-4000000/summary.json'


def comparisons(job_hook=route_job,publish=immutable,binder=bind):
    outputs=[]
    for row in roster():
        support=row['source_support_rows']//1000000;c=matched.paths(support,4000000)
        baseline_names=dict(occupancy=c['occupancy'],portfolio=prior.case(f'support{support}m-b0010')['name'])
        for comparator,name in baseline_names.items():
            identifier='r19-window-'+row['key']+'-vs-'+comparator
            rp=ROOT/'registrations'/(identifier+'-comparison-v1.json');out=BASE/(row['key']+'-vs-'+comparator+'.json')
            control=score_path(name);candidate=score_path(row['name'])
            publish(rp,dict(control=str(control),candidates={row['map_kind']:str(candidate)},
                output=str(out),parent_registration=binder(MASTER)))
            job_hook(identifier,[PYTHON,'-m',MODULE+'.reference_comparison',rp],seconds=300,
                threads=2,memory=6,disk=.02,outputs=[out],dependencies=[rp,control,candidate],priority=35)
            outputs.append(out)
    for mode in windows.MODES:
        pair=[case(f'support{s}m-{mode}') for s in [2,4]]
        identifier='r19-window-support-effect-'+mode;rp=ROOT/'registrations'/(identifier+'-v1.json');out=BASE/('support-'+mode+'.json')
        control,candidate=[score_path(r['name']) for r in pair]
        publish(rp,dict(control=str(control),candidates=dict(support4m=str(candidate)),
            output=str(out),parent_registration=binder(MASTER)))
        job_hook(identifier,[PYTHON,'-m',MODULE+'.reference_comparison',rp],seconds=300,
            threads=2,memory=6,disk=.02,outputs=[out],dependencies=[rp,control,candidate],priority=35)
        outputs.append(out)
    return outputs


def qualify():
    prior.validate();rows=roster();stored={};jobs=[]
    def fake_bind(path):
        key=str(path)
        if key in stored:return dict(path=key,sha256=hashlib.sha256(json.dumps(stored[key],sort_keys=True).encode()).hexdigest())
        if Path(path).exists():return bind(path)
        return dict(path=key,sha256='qualification-placeholder')
    def save(path,value):
        key=str(path);assert key not in stored;stored[key]=value
    def capture(identifier,argv,**kwargs):
        argv=list(map(str,argv))
        if argv[2]==MODULE+'.query_multistart_composition':argv[2]=MODULE+'.query_multistart_window_composition'
        spec=dict(id=identifier,argv=argv,gpu=kwargs.get('gpu',False),is_fit=kwargs.get('fit',False),
            seconds=kwargs['seconds'],threads=kwargs['threads'],memory_gib=kwargs['memory'],
            disk_gib=kwargs['disk'],expected_outputs=list(map(str,kwargs['outputs'])),env=kwargs.get('env') or {})
        validate_job(spec,read(ROOT/'campaign.json'));jobs.append(dict(spec=spec,dependencies=list(map(str,kwargs['dependencies']))))
    def staged(key,job_hook,publish):
        fn,changes=adapted_stage(key,job_hook,publish)
        return injected(fn,bind=fake_bind),changes
    # Replay all original staging with metadata/job writes captured in memory.
    for row in rows:
        fn=injected(prior.stage_case,MASTER=MASTER,QUAL=QUAL,BASE=BASE,GATE=GATE,case=case,case_paths=case_paths,
            validate=lambda:None,adapted_stage=staged,job=capture,immutable=save,bind=fake_bind,__file__=__file__)
        fn(row['key'])
        reg=stored[str(case_paths(row['key'])[2])]
        assert reg['parent_name']==row['name'] and reg['source_support_rows']==row['source_support_rows']
        assert reg['gates']==read(original.paths(1000000)[2])['gates'] and reg['reference_count']==4000000
        assert reg['query_methods']==original.METHODS
        assert all(not (ROOT/'placements'/row['name']/m/'dev_queries.00000000-4096.json').exists() for m in original.METHODS)
    comparisons(capture,save,fake_bind)
    assert len(jobs)==46
    ids=[j['spec']['id'] for j in jobs];assert len(ids)==len(set(ids))
    outputs=[p for j in jobs for p in j['spec']['expected_outputs']];assert len(outputs)==len(set(outputs))
    assert all(MODULE+'.query_multistart_composition' not in j['spec']['argv'] for j in jobs)
    for function in [prior.place,prior.score,prior.readout]:assert adapted(function).__code__ is function.__code__
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),
        bound_sources=[bind(m.__file__) for m in [prior,original,windows,matched]],
        corrected_inserter_qualification=bind(prior.repair.core.QUAL),cases=rows,
        virtual_job_count=len(jobs),unique_ids_outputs_and_resource_contracts=True,
        all_four_maps_two_checkpoints_eight_parent_portfolio_and_two_support_contrasts=True,
        original_placement_scorer_readout_code_objects_preserved=True,original_R19_thresholds_unchanged=True,
        original_single_parent_name_substitution_and_metadata_job_path_hooks_only=True,
        no_production_jobs_or_new_query_outcomes_written=True,completed_utc=now()))
    print('Four window compositions qualified: 46 virtual jobs; original numerical functions and gates.',flush=True)


def stage():
    prior.validate();q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    rows=roster();assert q['cases']==rows and read(GATE)['four_million_replication_gate']
    science=read(original.paths(1000000)[2])
    immutable(MASTER,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),cases=rows,
        original_four_million_gate=bind(GATE),original_composition=bind(prior.MASTER),
        window_transfer=bind(windows.REG),gates=science['gates'],methods=original.METHODS,
        primary=original.PRIMARY,baseline=original.BASELINE,reference_count=4000000,
        related_literature=science['related_literature'],
        scope='R19 composition extension, not a new optimizer: unchanged two/four farthest-first starts on every flow/union b0010 map at both actual2M/4M support. All four cells retained regardless of individual outcomes. No8M.',
        comparisons='Each four-start result versus its own two-sweep baseline, versus the matched four-start occupancy and METIS/PageRank b0010 parents, and4M versus2M support within each new window family. All six budgets retained.',
        reference_coordinates_and_window_owners_unchanged=True,protected_roles_opened=False,
        uncertainty='Pointwise paired public-development family intervals, conditional on fixed maps; no adjustment for adaptive exploration, multiplicity or optimizer seeds.',registered_utc=now()))
    for row in rows:stage_case(row['key'])
    outputs=comparisons()
    immutable(BASE/'staged.json',dict(status='complete',registration=bind(MASTER),
        gate_reports=list(map(str,[case_paths(r['key'])[3] for r in rows])),
        additional_comparisons=list(map(str,outputs)),completed_utc=now()))
    print('Four window compositions queued, retaining every support/family combination.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
