"""Retain both region and anchor-owner labels without a duplicate archive key."""
from .common import *
from .jobs import enqueue,spec
from . import composition_density as parent
import ast
import inspect
import sys
import types

REG=ROOT/'registrations/composition-density-save-recovery-v1.json'
BASE=ROOT/'scores/composition-density-save-recovery-v1'


def publication(path,value):
    immutable(path,dict(value,archive_schema_recovery=bind(REG)))


def build():
    original=inspect.getsource(parent.run)
    before='anchor_positions=anchor_positions,owner_labels=owner_labels,'
    after='anchor_positions=anchor_positions,anchor_owner_labels=owner_labels,'
    assert original.count(before)==1
    changed=original.replace(before,after)
    namespace=dict(parent.__dict__,BASE=BASE,immutable=publication)
    exec(compile(ast.parse(changed),__file__,'exec'),namespace)
    return namespace['run'],dict(parent=bind(parent.__file__),
        original_function_sha256=hashlib.sha256(original.encode()).hexdigest(),
        adapted_function_sha256=hashlib.sha256(changed.encode()).hexdigest(),
        change='Archive owner_labels remains the16 resampled region IDs from the qualified core; per-anchor original512-owner IDs use anchor_owner_labels. Only the archive keyword, output folder and recovery binding change.')


def register():
    _,adaptation=build();science=read(parent.REG);failed=[]
    for c in science['cases']:
        name='composition-density-regions-'+c['key']+'-v1';receipt=ROOT/'jobs'/name/'receipt.json'
        assert read(receipt)['status']=='failed';failed.append(bind(receipt))
    immutable(REG,dict(status='registered',source=bind(__file__),scientific_registration=bind(parent.REG),
        adaptation=adaptation,failed_executions=failed,
        reason='The completed resampling calculation reached serialization, which rejected a duplicate owner_labels keyword. Original empty folders, logs, receipts and resource costs remain retained; recompute the identical fixed draws into a fresh output directory.',registered_utc=now()))
    for name in ['composition-density-regions-'+c['key']+'-v1' for c in science['cases']]+['composition-density-regions-report-v1']:
        path=ROOT/'queue'/(name+'.json')
        if path.exists():path.rename(ROOT/'queue-cancelled'/path.name)
    for c in science['cases']:
        enqueue(spec('composition-density-save-recovery-'+c['key']+'-v1',MODULE+'.composition_density_recovery',['run',c['key']],
            threads=1,memory=3,seconds=600,disk=.01,outputs=[BASE/c['key']/'summary.json']),
            dependencies=[{**bind(REG),'status':'registered'}])
    enqueue(spec('composition-density-save-recovery-report-v1',MODULE+'.composition_density_recovery',['report'],
        threads=1,memory=2,seconds=180,disk=.01,outputs=[parent.REPORT]),
        dependencies=[dict(path=str(BASE/c['key']/'summary.json'),status='complete') for c in science['cases']])


def validate():
    r=read(REG);assert r['source']==bind(__file__) and r['adaptation']==build()[1]
    checked(r['scientific_registration'])


def run(key):
    validate();build()[0](key)


def report():
    validate();f=types.FunctionType(parent.report.__code__,dict(parent.__dict__,BASE=BASE,immutable=publication))
    f()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
