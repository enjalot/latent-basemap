"""Versioned retry of the failed R48 pilot with only its projection fix."""
from .common import *
from . import window_aware_query_pilot as original
from . import window_aware_query_core_v2 as core
from .queue_phase_v11 import injected
import sys

AMENDMENT=ROOT/'registrations/round48-window-aware-query-projection-amendment-v2.json'
QUAL=ROOT/'reports/window-aware-query-pilot-qualification-v2.json'
REG=ROOT/'registrations/round48-window-aware-query-pilot-v2.json'
BASE=original.BASE/'projection-v2'
OUT=BASE/'pilot.json'
WORK={}


def validate():
    original.validate();q=read(QUAL)
    assert q['status']=='passed' and q['producer']==bind(__file__) and q['core']==bind(core.__file__)
    assert q['source']==bind(q['source']['path']) and q['amendment']==bind(AMENDMENT)
    for b in q['bound_sources']:assert bind(b['path'])==b
    if REG.exists():
        r=read(REG);assert r['execution_adapter']==bind(__file__) and r['qualification']==bind(QUAL)


def worker_init(config):
    original.worker_init(config);WORK.clear();WORK.update(original.WORK)


def task(row):return injected(original.task,core=core,WORK=WORK)(row)


def publish(path,value):
    immutable(path,dict(value,execution_adapter=bind(__file__),projection_amendment=bind(AMENDMENT),
        original_source_and_query_gates_unchanged=True))


def routine():
    return injected(original.run,validate=validate,REG=REG,QUAL=QUAL,BASE=BASE,OUT=OUT,core=core,
        worker_init=worker_init,task=task,WORK=WORK,immutable=publish)


def run():
    f=routine();assert f.__code__ is original.run.__code__;f()


def retry_job(identifier,argv,**kwargs):
    assert identifier=='r48-window-aware-query-source-pilot' and argv[2]==MODULE+'.window_aware_query_pilot'
    argv=list(argv);argv[2]=MODULE+'.window_aware_query_pilot_v2'
    kwargs['dependencies']=[*kwargs['dependencies'],AMENDMENT]
    original.job(identifier+'-projection-v2',argv,**kwargs)


def stage():
    validate();injected(original.stage,validate=validate,REG=REG,QUAL=QUAL,BASE=BASE,OUT=OUT,core=core,
        immutable=publish,job=retry_job)()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
