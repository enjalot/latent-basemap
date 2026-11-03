"""Two unexecuted stdlib table-driven checks of the v3 controller migration.

Isolation helpers are source-copied from the reviewed v1 wrapper fixture;
no numerical libraries or qualification handlers are imported or executed.
"""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import copy
import hashlib
import json
import os
import sys
import tempfile
import unittest

from . import common,durable_common,architecture_resources
from . import architecture_qualification_runner_v3 as runner

SOURCE_BINDINGS=[common.bind(m.__file__) for m in (common,durable_common,architecture_resources,runner)]
RUNNER_BYTES=Path(runner.__file__).read_bytes()


class RunnerMigrationFixture(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        base=Path(os.environ['STRUCTURED_FIXTURE_TMPDIR'])
        assert base.is_absolute() and base==base.resolve()
        self.temp=Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix='runner-',dir=base)))
        self.root=self.temp/'root';self.repo=self.temp/'repo';self.package=self.repo/'experiments/structured_basemap_20261031'
        for p in (self.root/'registrations',self.root/'reviews',self.root/'jobs',self.root/'specs',self.root/'queue/cpu',self.root/'queue/gpu',self.root/'phase-b/probe',self.package,self.repo/'basemap'):
            p.mkdir(parents=True,exist_ok=True)
        self.runner_file=self.package/'architecture_qualification_runner_v3.py';self.runner_file.write_bytes(RUNNER_BYTES)
        for module in ['operations_b_v2','architecture_dispatch_v1','architecture_resources',*(v[0] for v in runner.SUITES.values())]:(self.package/(module+'.py')).write_text('# Synthetic identity; never imported.\n')
        self.ident='B-runner-fixture';self.job=self.root/'jobs'/self.ident;self.job.mkdir()
        self.request_path=self.root/'registrations/request.json';self.output=self.root/'phase-b/probe/result.json'
        self.fake_sys=SimpleNamespace(dont_write_bytecode=True,flags=SimpleNamespace(optimize=0),argv=['synthetic-module',str(self.request_path)],modules={},version='stdlib-fixture')
        env={key:'1' for key in runner.THREAD_KEYS};env.update(STRUCTURED_JOB_ID=self.ident,NVIDIA_TF32_OVERRIDE='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',CUDA_VISIBLE_DEVICES='')
        self.fake_os=SimpleNamespace(environ=env,getpid=lambda:401,sched_getaffinity=lambda _:set([7]))
        self.processes={400:dict(pid=400,state='S',ppid=1,pgrp=400,start_ticks=90),401:dict(pid=401,state='S',ppid=400,pgrp=401,start_ticks=100)}
        self.resource_calls=[]
        def guard_resource(name):
            def check(spec,*extra):
                self.assertEqual(spec,self.spec)
                if name=='admitted_membership':self.assertEqual(extra,(self.root/'specs/spec.json',))
                self.resource_calls.append(name)
            return check
        resource_stub=SimpleNamespace(**{key:guard_resource(key) for key in ('admitted_membership','review_allowlist','authority')})
        for key,value in [('ROOT',self.root),('REPO',self.repo),('__file__',str(self.runner_file)),('sys',self.fake_sys),('os',self.fake_os),
                          ('resources',resource_stub),('bind',self.bind),('checked',self.checked),('read',self.read),('write',self.write),
                          ('process',lambda pid:dict(self.processes[pid])),('Path',self.path)]:
            self.stack.enter_context(mock.patch.object(runner,key,value))
        completion=self.write(self.root/'reviews/completion.json',dict(status='complete',all_four_cells_and_required_analyses_complete=True))
        review=self.write(self.root/'reviews/controls.json',dict(status='passed',unresolved_material_objections=[],completion=completion))
        controller_source=self.bind(self.package/'operations_b_v2.py')
        controller=self.write(self.root/'reviews/controller.json',dict(status='passed',unresolved_material_objections=[],controller_source=controller_source,dispatch_source=self.bind(self.package/'architecture_dispatch_v1.py'),resource_policy_source=self.bind(self.package/'architecture_resources.py')))
        baseline=self.write(self.root/'registrations/storage.json',dict(controls_review=review,controls_completion=completion))
        authority=self.write(self.root/'registrations/authority.json',dict(compatible_ancestor_authorities=[]))
        transition_review=self.write(self.root/'reviews/transition.json',dict(status='passed',unresolved_material_objections=[],controls_review=review,controller_review=controller,controller_source=controller_source,dispatch_source=self.bind(self.package/'architecture_dispatch_v1.py'),resource_policy_source=self.bind(self.package/'architecture_resources.py')))
        receipt=self.write(self.root/'registrations/transition.json',dict(status='reviewed_transition_committed',phase='B',review=transition_review,controls_completion=completion,storage_baseline=baseline,architecture_authority=authority))
        self.state=dict(phase_a_complete=True,phase_b_numerical_authorized=True,controls_completion=completion,controls_review=review,
                        controller_review=controller,phase_b_storage_baseline=baseline,architecture_authority=authority,phase_transition=receipt)
        self.write(self.root/'state.json',self.state)
        self.request=dict(status='registered',phase='B',task_id=self.ident,output=str(self.output),
                          project_import_roots=[str(self.repo/'basemap'),str(self.repo/'experiments')],suites=[dict(name='p4',backend='cpu')])
        request_binding=self.write(self.request_path,self.request)
        self.spec=dict(id=self.ident,phase='B',kind='qualification',gpu=False,qualification_request=request_binding,
                       argv=['/synthetic/python','-B','-m',common.MODULE+'.architecture_qualification_runner_v3',str(self.request_path)],
                       disk_paths=[str(self.output.parent)],outputs=[str(self.output)],
                       sources=[self.bind(p) for p in sorted(self.repo.rglob('*.py'))]+[request_binding])
        self.live=dict(status='running',phase='B',id=self.ident,spec=self.spec,cpu_affinity=[7],
                       controller=self.processes[400],child=self.processes[401])
        self.save_spec()

    def confined(self,path):
        path=Path(path)
        resolved=path.resolve()
        if path!=resolved or not resolved.is_relative_to(self.temp):raise AssertionError('Fixture attempted external/noncanonical filesystem authority: '+str(path))
        return path

    def path(self,*parts):
        path=Path(*parts)
        if path==Path('/proc/self/cmdline'):
            return SimpleNamespace(read_bytes=lambda:b'\0'.join(v.encode() for v in self.actual_command)+b'\0')
        if path.is_relative_to('/proc'):raise AssertionError('Unstubbed process read: '+str(path))
        return path

    def bind(self,path):
        path=self.confined(path)
        return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def checked(self,binding):
        if self.bind(binding['path'])!=binding:raise AssertionError('Changed fixture binding')
        return Path(binding['path'])

    def read(self,path):return json.loads(self.confined(path).read_text())

    def write(self,path,value):
        path=self.confined(path);durable_common.write(path,value);return self.bind(path)

    def save_spec(self):
        self.live['spec']=self.spec
        self.write(self.job/'spec.json',self.spec);self.write(self.job/'state.json',self.live)
        spec_binding=self.write(self.root/'specs/spec.json',self.spec)
        self.write(self.root/'queue'/('gpu' if self.spec['gpu'] else 'cpu')/(self.ident+'.json'),dict(spec=spec_binding))
        self.actual_command=list(self.spec['argv'])

    def save_request(self):
        new=self.write(self.request_path,self.request)
        self.spec['sources']=[b for b in self.spec['sources'] if b['path']!=str(self.request_path)]+[new]
        self.spec['qualification_request']=new;self.save_spec()

    def edit_bound(self,parent,key,change):
        value=self.read(parent[key]['path']);change(value);parent[key]=self.write(parent[key]['path'],value)

    def publish_join(self,controller,transition,receipt):
        self.state['controller_review']=self.write(self.root/'reviews/controller.json',controller)
        transition=dict(transition,controller_review=self.state['controller_review'])
        receipt=dict(receipt,review=self.write(self.root/'reviews/transition.json',transition))
        self.state['phase_transition']=self.write(self.root/'registrations/transition.json',receipt)
        self.write(self.root/'state.json',self.state)

    def test_valid_v3_join_and_exact_cli_migration(self):
        value=runner.authorize(self.request_path)
        self.assertEqual(value[0],self.spec);self.assertFalse(self.output.exists())
        self.assertEqual(self.resource_calls,['admitted_membership','review_allowlist','authority'])
        self.spec['argv'][3]=common.MODULE+'.architecture_qualification_runner_v2';self.save_spec()
        with self.assertRaisesRegex(RuntimeError,'exact admitted'):runner.launch_witness(self.job,self.live,self.spec,self.request_path)

    def test_independent_source_join_mutations(self):
        receipt=self.read(self.state['phase_transition']['path'])
        transition=self.read(receipt['review']['path']);controller=self.read(self.state['controller_review']['path'])
        fields=('controller_source','dispatch_source','resource_policy_source')
        for side in ('transition','controller'):
            for field in fields:
                for mode in ('wrong','missing'):
                    c=copy.deepcopy(controller);t=copy.deepcopy(transition);record=t if side=='transition' else c
                    if mode=='missing':del record[field]
                    else:record[field]['sha256']='0'*64
                    self.publish_join(c,t,receipt)
                    with self.subTest(side=side,field=field,mode=mode),self.assertRaises((RuntimeError,KeyError)):
                        runner.transition_witness(self.state)
        old=self.package/'operations_b_v1.py';old.write_text('# Obsolete synthetic controller\n')
        for side in ('transition','controller'):
            c=copy.deepcopy(controller);t=copy.deepcopy(transition);record=t if side=='transition' else c
            record['controller_source']=self.bind(old);self.publish_join(c,t,receipt)
            with self.subTest(side=side,stale=True),self.assertRaisesRegex(RuntimeError,'controller source/review'):
                runner.transition_witness(self.state)
        for field in fields:
            self.publish_join(controller,transition,receipt)
            source=Path(controller[field]['path']);original=source.read_bytes();source.write_bytes(original+b'# changed\n')
            with self.subTest(current_source=field),self.assertRaisesRegex(RuntimeError,'source/review'):
                runner.transition_witness(self.state)
            source.write_bytes(original)
        self.publish_join(controller,transition,receipt);runner.transition_witness(self.state)


def main(destination):
    if sys.flags.optimize:raise RuntimeError('Nonoptimized metadata fixture Python required')
    forbidden={'torch','numpy','scipy','sklearn','numba'}
    if any(name.split('.')[0] in forbidden for name in sys.modules):raise RuntimeError('Numerical import before metadata fixtures')
    assert sys.dont_write_bytecode
    assert Path(destination).is_absolute() and Path(destination).is_relative_to(common.ROOT/'reports')
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(RunnerMigrationFixture)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if any(name.split('.')[0] in forbidden for name in sys.modules):raise RuntimeError('Numerical import during metadata fixtures')
    output=dict(status='passed' if result.wasSuccessful() else 'failed',tests_run=result.testsRun,
        failures=[dict(test=str(test),traceback=trace) for test,trace in result.failures+result.errors],
        source_bindings=SOURCE_BINDINGS+[common.bind(__file__)],completed_utc=common.now(),
        scope='Two table-driven metadata-only v3 controller/policy/source/argv migration checks; no native numerical qualification.')
    durable_common.immutable(destination,output)
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':raise SystemExit(main(sys.argv[1]))
