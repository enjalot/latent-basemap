"""Bind the existing heldout density prefix and audit deferred portfolio jobs."""
from .common import *
from .stage_benchmarks import job
from . import support_reference_evaluation as original
from .support_reference_transfer import CASES,paths
import ast
import copy
import inspect
import sys

REG=ROOT/'registrations/matched-support-query-admission-v2.json'
QUAL=ROOT/'reports/matched-support-query-admission-qualification-v2.json'
DEFERRED=ROOT/'registrations/matched-support-deferred-exports-v1.json'


def adapted():
    tree=ast.parse(inspect.getsource(original.stage_queries));changed=0
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and node.value=='ref_heldout':
            node.value='ref_heldout-prefix1000000';changed+=1
    assert changed==1
    namespace=dict(original.__dict__)
    exec(compile(ast.fix_missing_locations(tree),original.__file__,'exec'),namespace)
    return namespace['stage_queries'],changed


def run(name):
    q=read(QUAL);assert q['source']==bind(Path(__file__)) and q['original']==bind(original.__file__)
    assert q['status']=='passed';adapted()[0](name)


def stage():
    assert read(original.QUAL)['status']=='passed';_,changed=adapted();sources=[]
    for count,population,role in [(1000000,'ref_heldout-prefix1000000','ref_heldout'),(4000000,'proj_8m-prefix4000000','proj_8m')]:
        p=ROOT/'data/density/openalex-denseon'/population/'complete.json';d=read(p)
        assert d['status']=='complete' and d['reference_count']==count and d['role']==role
        sources.append(bind(p))
    immutable(QUAL,dict(status='passed',original=bind(original.__file__),source=bind(Path(__file__)),
        path_literal_replacements=changed,existing_population_bindings=sources,
        numerical_producers_and_query_methods_unchanged=True,completed_utc=now()))
    entries=[];successors=[]
    for support,count in CASES:
        c=paths(support,count)
        for name in original.names(c):
            old='matched-'+name+'-stage-queries';new=old+'-density-prefix-v2'
            qp=ROOT/'queue'/(old+'.json');queue=read(qp);spec=read(queue['job']['path'])
            assert not (ROOT/'jobs'/old/'state.json').exists()
            immutable(ROOT/'queue-cancelled'/(old+'.json'),dict(successor=new,
                reason='Existing1M density source folder is ref_heldout-prefix1000000; qualify only this path literal before any query-stage admission.',cancelled_utc=now()))
            argv=spec['argv'][:];argv[2]=MODULE+'.support_reference_admission_v2';argv[3]='run'
            job(new,argv,gpu=spec['gpu'],fit=spec['is_fit'],seconds=spec['seconds'],threads=spec['threads'],
                memory=spec['memory_gib'],disk=spec['disk_gib'],outputs=spec['expected_outputs'],dependencies=[*queue['dependencies'],REG,QUAL],priority=queue['priority'])
            successors.append(dict(original=queue['job'],successor=bind(ROOT/'specs'/(new+'.job.json'))))
        stage_id=c['tag']+'-stage-portfolio';sp=ROOT/'specs'/(stage_id+'.job.json');s=read(sp)
        assert s['argv']==[PYTHON,'-m',MODULE+'.support_reference_evaluation','stage_portfolio',str(support),str(count)]
        for arm in original.ARMS:
            artifact=ROOT/'fits'/(c['occupancy']+'-portfolio-'+arm+'-d2')/'fit.json'
            entries.append(dict(kind='deferred_portfolio_fit_producer_admission',artifact=str(artifact),
                producer_job=stage_id,producer_spec=bind(sp),producer_core=bind(original.__file__),
                deferred=True,direct_numerical_export=False,
                eventual_fit_job=c['tag']+'-portfolio-'+arm+'-finish',
                eventual_core=bind(Path(__file__).with_name('adaptive_reference_finish.py')),
                eventual_admission_output=str(c['folder']/'portfolio-staged.json'),
                proof='Unchanged stage_portfolio registers this exact finish job andfit output. Once admission completes the ordinary producer graph must resolve it. This audit doesnot mark thefit complete or make it scheduler-ready.'))
    immutable(DEFERRED,dict(status='audited',entries=entries,parent_registration=bind(original.REG),
        source=bind(Path(__file__)),audited_utc=now()))
    immutable(REG,dict(status='admitted',successors=successors,qualification=bind(QUAL),
        deferred_exports=bind(DEFERRED),original_registration=bind(original.REG),source=bind(Path(__file__)),admitted_utc=now()))
    print('Sixteen unstarted query admissions use the validated density prefix; eight deferred portfolio fit producers audited.',flush=True)


if __name__=='__main__':{'stage':stage,'run':run}[sys.argv[1]](*sys.argv[2:])
