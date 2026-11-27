"""Record this campaign's actual live-job inventory around request timing."""
from .common import *
from .jobs import enqueue,spec
from . import request_costs as parent
from .scheduler import alive
import ast
import inspect
import sys

REG=ROOT/'registrations/local-request-runtime-observer-v1.json'


def snapshot():
    jobs=[]
    for path in sorted((ROOT/'jobs').glob('*/state.json')):
        if (path.parent/'receipt.json').exists():continue
        d=read(path)
        if d.get('status')=='running':
            jobs.append(dict(id=path.parent.name,controller_alive=alive(d.get('controller',{})),
                child_alive=alive(d.get('child',{})),state_updated_utc=d.get('updated_utc'),spec=d.get('spec')))
    return dict(observed_utc=now(),jobs=jobs,controller=read(ROOT/'controller.json'))


def build():
    original=inspect.getsource(parent.run)
    marker="read(ROOT/'queue-status.json') if (ROOT/'queue-status.json').exists() else None"
    assert original.count(marker)==2
    adapted=original.replace(marker,'_snapshot()')
    marker="name=name,repeat=repeat,records=records,"
    assert adapted.count(marker)==1
    adapted=adapted.replace(marker,"runtime_observer=bind(_observer_reg),"+marker)
    env=dict(parent.__dict__,_snapshot=snapshot,_observer_reg=REG)
    exec(compile(ast.parse(adapted),__file__,'exec'),env)
    return env['run'],dict(original_function_sha256=hashlib.sha256(original.encode()).hexdigest(),
        adapted_function_sha256=hashlib.sha256(adapted.encode()).hexdigest(),
        change='Replace the prior campaign queue-status filename with live PID/start-tick verified state snapshots from this campaign, outside all timed requests. No numerical, request, ordering or latency arithmetic changes.')


def register():
    _,adaptation=build()
    for repeat in range(3):
        for name in parent.CASES:
            old=f'local-request-r{repeat}-{name}-v1';state=ROOT/'jobs'/old/'state.json'
            if state.exists():assert read(state)['status']=='deferred'
            assert not (ROOT/'jobs'/old/'receipt.json').exists()
    immutable(REG,dict(status='registered',source=bind(__file__),scientific_registration=bind(parent.REG),
        parent_source=bind(parent.__file__),adaptation=adaptation,
        reason='Static review found optional snapshots referenced queue-status.json from the prior controller; this campaign publishes controller.json plus per-job states. Correct observation before any timing job executes.',registered_utc=now()))
    for repeat in range(3):
        for name in parent.CASES:
            old=f'local-request-r{repeat}-{name}-v1';p=ROOT/'queue'/(old+'.json')
            if p.exists():p.rename(ROOT/'queue-cancelled'/p.name)
            enqueue(spec(f'local-request-observed-r{repeat}-{name}-v1',MODULE+'.request_cost_runtime',['run',name,repeat],
                threads=4,memory=24,seconds=1800,gpu=True,disk=.03,outputs=[parent.BASE/name/f'repeat{repeat}.json']),
                dependencies=[{**bind(REG),'status':'registered'},dict(path=str(parent.QUAL),status='passed')])


def run(name,repeat):
    reg=read(REG);assert reg['source']==bind(__file__) and reg['parent_source']==bind(parent.__file__)
    checked(reg['scientific_registration']);routine,adaptation=build();assert adaptation==reg['adaptation']
    routine(name,repeat)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
