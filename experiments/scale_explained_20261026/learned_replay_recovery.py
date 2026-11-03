"""Replay historical top15 IDs through their retained reference positions."""
from .common import *
from .jobs import enqueue,spec
from . import learned_routing as parent
import ast
import inspect
import sys

REG=ROOT/'registrations/learned-routing-incumbent-schema-recovery-v1.json'


def build():
    source=inspect.getsource(parent.score)
    before="load(original['arrays'][k])"
    after="(ids[:n][load(original['arrays']['retrieval_top15_reference_positions'])] if k=='map_top15_reference_ids' else load(original['arrays'][k]))"
    assert source.count(before)==1;changed=source.replace(before,after)
    marker="canonical_incumbent_replayed=replay,"
    assert changed.count(marker)==1
    changed=changed.replace(marker,marker+"historical_schema_recovery=bind(_recovery_reg),")
    namespace=dict(parent.__dict__,_recovery_reg=REG)
    exec(compile(ast.parse(changed),__file__,'exec'),namespace)
    return namespace['score'],dict(parent_source=bind(parent.__file__),
        original_function_sha256=hashlib.sha256(source.encode()).hexdigest(),
        adapted_function_sha256=hashlib.sha256(changed.encode()).hexdigest(),
        change='Only expected historical top15 IDs are recovered from retained global reference positions; scored values and all exact equality checks remain unchanged. Add this binding to the summary.')


def register():
    _,adaptation=build();failed=ROOT/'jobs/learned-routing-v1-score-incumbent_replay/receipt.json'
    assert read(failed)['status']=='failed'
    immutable(REG,dict(status='registered',source=bind(__file__),scientific_registration=bind(parent.REG),
        adaptation=adaptation,failed_execution=bind(failed),
        reason='Historical score schema stores retrieval_top15_reference_positions rather than map_top15_reference_ids. Recover exact IDs using the already bound reference order and retain the all-query equality requirement.',registered_utc=now()))
    path=ROOT/'queue/learned-routing-v1-score-incumbent_replay.json'
    if path.exists():path.rename(ROOT/'queue-cancelled'/path.name)
    enqueue(spec('learned-routing-incumbent-schema-recovery-v1',MODULE+'.learned_replay_recovery',['run'],
        threads=2,memory=8,seconds=1800,disk=.1,outputs=[parent.BASE/'incumbent_replay/scores.json']),
        dependencies=[{**bind(REG),'status':'registered'},*[dict(path=str(parent.BASE/a/'routes.json'),status='complete') for a in parent.ARMS[1:]]])


def run():
    reg=read(REG);assert reg['source']==bind(__file__);checked(reg['scientific_registration'])
    routine,adaptation=build();assert adaptation==reg['adaptation'];routine('incumbent_replay')


if __name__=='__main__':globals()[sys.argv[1]]()
