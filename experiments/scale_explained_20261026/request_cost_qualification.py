"""Preserve the failed qualifier and repair its shadowed result-list name."""
from .common import *
from .jobs import enqueue,spec
from . import request_costs as parent
import ast
import inspect
import sys

REG=ROOT/'registrations/local-request-qualification-recovery-v1.json'


def build():
    original=inspect.getsource(parent.qualify);tree=ast.parse(original)
    loops=[node for node in tree.body[0].body if isinstance(node,ast.For) and ast.unparse(node.target)=='kind']
    assert len(loops)==1
    changes=0
    class Rename(ast.NodeTransformer):
        def visit_Name(self,node):
            nonlocal changes
            if node.id=='records':node.id='fixture_records';changes+=1
            return node
    Rename().visit(loops[0]);assert changes==6,changes
    ast.fix_missing_locations(tree);adapted=ast.unparse(tree)
    marker='source_replay=bind(fresh_source_batches.parent.BASE / \'development-replay.json\')'
    assert adapted.count(marker)==1
    adapted=adapted.replace(marker,"qualification_recovery=bind(_recovery_reg), "+marker)
    env=dict(parent.__dict__,_recovery_reg=REG)
    exec(compile(ast.parse(adapted),__file__,'exec'),env)
    return env['qualify'],dict(original_function_sha256=hashlib.sha256(original.encode()).hexdigest(),
        adapted_function_sha256=hashlib.sha256(adapted.encode()).hexdigest(),local_name_replacements=changes,
        change='Rename only the synthetic structured-record array so it does not overwrite the result list. Preserve every fixture, equality assertion, real query and numerical function.')


def register():
    _,adaptation=build();failure=ROOT/'jobs/local-request-qualification-v1/receipt.json'
    assert read(failure)['status']=='failed' and not parent.QUAL.exists()
    immutable(REG,dict(status='registered',source=bind(__file__),scientific_registration=bind(parent.REG),
        original_failure=bind(failure),adaptation=adaptation,
        failure='The first map completed every forward/reversed replay, then append() encountered the synthetic array shadowing the result list. No timing runs were admitted.',registered_utc=now()))
    p=ROOT/'queue/local-request-qualification-v1.json'
    if p.exists():p.rename(ROOT/'queue-cancelled'/p.name)
    enqueue(spec('local-request-qualification-recovery-v1',MODULE+'.request_cost_qualification',['run'],
        threads=4,memory=24,seconds=1800,gpu=True,disk=.05,outputs=[parent.QUAL]),
        dependencies=[{**bind(REG),'status':'registered'}])


def run():
    reg=read(REG);assert reg['source']==bind(__file__);checked(reg['scientific_registration'])
    routine,adaptation=build();assert adaptation==reg['adaptation'];routine()


if __name__=='__main__':globals()[sys.argv[1]]()
