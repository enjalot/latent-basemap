"""Authorize PCA control's extra query methods without changing its frozen fit."""
from .common import *
from . import plane_pursuit_evaluation as original
from . import reference_geometry as geometry
from . import reference_queries
from . import reference_query_extension_score_v2 as scorer
from .queue_phase_v11 import injected
from .stage_benchmarks import job
import sys


REG=ROOT/'registrations/round27-plane-method-admission-v2.json'
QUAL=ROOT/'reports/plane-method-admission-qualification-v2.json'
EXTRA=['querygeometry_source15_r1','querylines8_s1','querylines8_s2']


def extra_path(name):
    return ROOT/'registrations/plane-pursuit'/(name+'-base-methods-v2.json')


def extra_record(c):
    fit=read(c['fit']);assert c['arm']=='pca' and fit['dimension']==2
    assert read(fit['registration']['path'])['query_methods']==['micro_source10','queryfermi_source10']
    return dict(status='registered',parent_name=c['name'],parent_fit=bind(c['fit']),
        query_methods=EXTRA,original_fit_registration=fit['registration'],
        research_registration=bind(original.REG),method_admission=bind(REG),
        source=bind(Path(__file__)),registered_utc=now())


def validate():
    original.validate();q=read(QUAL);r=read(REG)
    assert q['status']=='passed' and q['source']==r['source']==bind(Path(__file__))
    assert r['qualification']==bind(QUAL) and q['original']==bind(original.__file__)
    for b in q['bound_sources']:assert bind(b['path'])==b


def routed_job(identifier,argv,**kwargs):
    argv=list(map(str,argv))
    if argv[2]==MODULE+'.plane_pursuit_evaluation':argv[2]=MODULE+'.plane_pursuit_execution_v2'
    kwargs['dependencies']=[*kwargs['dependencies'],REG,QUAL]
    return job(identifier,argv,**kwargs)


def routed_ensure(producers,identifier,argv,**kwargs):
    return injected(original.ensure_job,job=routed_job)(producers,identifier,argv,**kwargs)


def pca_command(c,argv):
    argv=list(map(str,argv));changed=None
    if argv[2]==MODULE+'.reference_geometry':
        assert argv[3]==c['name'];argv=[PYTHON,'-m',MODULE+'.plane_pursuit_execution_v2','geometry',c['name']];changed='geometry'
    elif argv[2:4]==[MODULE+'.support_reference_evaluation','score'] and argv[5] in EXTRA:
        assert argv[4]==c['name'];argv=[PYTHON,'-m',MODULE+'.plane_pursuit_execution_v2','base_score',c['name'],argv[5]];changed='score'
    return argv,changed


def base_queries(c,producers):
    if c['arm']!='pca':
        return injected(original.base_queries,ensure_job=routed_ensure)(c,producers)
    rp=extra_path(c['name']);immutable(rp,extra_record(c))
    out=ROOT/'reports/support-reference-query-admissions'/(c['name']+'.json')
    assert not out.exists(), 'PCA extended admission unexpectedly already exists'
    def submit(identifier,argv,**kwargs):
        argv,changed=pca_command(c,argv)
        if changed:kwargs['dependencies']=[*kwargs['dependencies'],rp]
        return routed_ensure(producers,identifier,argv,**kwargs)
    injected(original.admission.adapted()[0],job=submit)(c['name'])


def geometry_context(name):
    _,_,fp,fit,p,world,anchors=reference_queries.context(name)
    rp=extra_path(name);r=read(rp)
    assert r['parent_fit']==bind(fp) and r['method_admission']==bind(REG)
    assert r['original_fit_registration']==fit['registration']
    return rp,r,fp,fit,p,world,anchors


def run_geometry(name):
    validate();function=injected(geometry.run,context=geometry_context)
    assert function.__code__ is geometry.run.__code__;function(name)


def base_score(name,method):
    validate();assert method in EXTRA
    fp=ROOT/'fits'/name/'fit.json';fit=read(fp);p=read(fit['partition']['path'])
    placement=read(ROOT/'placements'/name/method/'dev_queries.00000000-4096.json')
    rp=Path(placement['registration']['path']);r=read(rp)
    assert placement['registration']==bind(rp) and r['parent_fit']==bind(fp) and r['parent_name']==name
    if method==EXTRA[0]:assert rp==extra_path(name) and r['method_admission']==bind(REG)
    else:assert r['qualification']==bind(ROOT/'reports/query-lines-qualification-v1.json')
    def annotated(path,value):
        identity=dict(value['identity'],source_support_rows=p['source_support_rows'],
            fitted_reference_count=fit['reference_count'],dimension=2,root_hierarchy_recipe='direct512METIS',
            training_rows_field_semantics='Fitted reference count; actual source support is source_support_rows.')
        write(path,dict(value,identity=identity,source_support_rows=p['source_support_rows'],
            plane_evaluation_registration=bind(original.REG),method_admission=bind(REG),
            numerical_scorer_unchanged=True,score_adapter=bind(Path(__file__))))
    function=injected(scorer.run,write=annotated)
    assert function.__code__ is scorer.run.__code__;function(rp,name,method)


def stage_case(*args):return run('stage_case',*args)


def run(action,*args):
    validate()
    function=injected(getattr(original,action),job=routed_job,ensure_job=routed_ensure,
        base_queries=base_queries,stage_case=stage_case)
    assert function.__code__ is getattr(original,action).__code__
    return function(*args)


def qualify():
    original.validate();captured=[];registrations=[]
    c=original.case(2,1000000,'pca')
    function=original.admission.adapted()[0]
    injected(function,job=lambda i,a,**k:captured.append((i,*pca_command(c,a),k)),
        immutable=lambda p,v:registrations.append((p,v)))(c['name'])
    assert sum(r[2]=='geometry' for r in captured)==1
    assert sum(r[2]=='score' for r in captured)==3
    for _,argv,changed,_ in captured:
        if changed:assert argv[2]==MODULE+'.plane_pursuit_execution_v2'
    assert len(registrations)==2
    assert injected(geometry.run,context=geometry_context).__code__ is geometry.run.__code__
    assert injected(scorer.run).__code__ is scorer.run.__code__
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),original=bind(original.__file__),
        bound_sources=[bind(m.__file__) for m in [geometry,reference_queries,scorer,original.admission,original.admission.original]],
        captured_stage_jobs=len(captured),captured_registration_writes=len(registrations),
        geometry_commands_routed=1,extra_score_commands_routed=3,
        geometry_and_scorer_code_objects_preserved=True,all_original_fit_bytes_unchanged=True,
        no_query_quality_outcome_read=True,completed_utc=now()))
    print('R27 PCA method admission qualified: one geometry and three scorer routes; no numerical change.',flush=True)


def admit():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    old='r27-initial-source-admit';new=old+'-method-admission-v2'
    qp=ROOT/'queue'/(old+'.json');e=read(qp);s=read(e['job']['path'])
    assert not (ROOT/'jobs'/old/'state.json').exists()
    assert read(ROOT/'queue-cancelled'/qp.name)['successor']==new
    immutable(REG,dict(status='admitted',source=bind(Path(__file__)),qualification=bind(QUAL),
        original_evaluation=bind(original.REG),original_job=e['job'],successor=new,
        reason='The reused PCA fit only registered its two original query methods. A separate bound registration authorizes the planned geometry/line controls; all original fit artifacts and numerical kernels remain unchanged.',
        numerical_attempt_failed=False,admitted_utc=now()))
    routed_job(new,[PYTHON,'-m',MODULE+'.plane_pursuit_execution_v2','admit'],
        gpu=s['gpu'],fit=s['is_fit'],seconds=s['seconds'],threads=s['threads'],memory=s['memory_gib'],disk=s['disk_gib'],
        outputs=s['expected_outputs'],dependencies=e['dependencies'],priority=e['priority'])
    print('R27 unstarted admission replaced with qualified explicit PCA method extension.',flush=True)


if __name__=='__main__':
    action=sys.argv[1];args=sys.argv[2:]
    if action=='qualify':qualify()
    elif action=='install':admit()
    elif action=='geometry':run_geometry(*args)
    elif action=='base_score':base_score(*args)
    else:run(action,*args)
