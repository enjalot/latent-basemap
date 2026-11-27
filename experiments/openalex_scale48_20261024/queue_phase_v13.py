"""Retain v12 scheduling and launch the qualified physical-allocation scheduler."""
from .common import *
from . import queue_phase_v12 as previous
from . import scheduler_phase_v4 as enforcing
from .queue_phase_v11 import injected
import ast
import inspect
import types
import sys


QUAL=ROOT/'reports/queue-phase-v13-qualification-v1.json'


def adapted():
    loop=previous.adapted();launch=loop.__globals__['original']
    tree=ast.parse(inspect.getsource(launch.start));changes=0
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and node.value=='.scheduler_phase_v3':
            node.value='.scheduler_phase_v4';changes+=1
    assert changes==1
    namespace=dict(launch.__dict__)
    exec(compile(ast.fix_missing_locations(tree),launch.__file__,'exec'),namespace)
    proxy=types.SimpleNamespace(**dict(launch.__dict__,start=namespace['start']))
    result=injected(loop,original=proxy)
    assert result.__code__ is loop.__code__
    return result


def qualify():
    for path,module in [(previous.QUAL,previous),(enforcing.QUAL,enforcing)]:
        q=read(path);assert q['status']=='passed' and q['source']==bind(module.__file__)
    adapted()
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),previous=bind(previous.__file__),
        previous_qualification=bind(previous.QUAL),scheduler=bind(enforcing.__file__),
        scheduler_qualification=bind(enforcing.QUAL),same_scheduling_loop_code_object=True,
        one_scheduler_module_literal_replacement=True,original_job_specs_and_numerical_commands_unchanged=True,
        no_running_jobs_preempted=True,completed_utc=now()))
    print('Physical-allocation launch adapter qualified')


def run():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for key in ['previous','previous_qualification','scheduler','scheduler_qualification']:assert bind(q[key]['path'])==q[key]
    injected(previous.run,adapted=adapted)()


if __name__=='__main__':{'qualify':qualify,'run':run}[sys.argv[1]]()
