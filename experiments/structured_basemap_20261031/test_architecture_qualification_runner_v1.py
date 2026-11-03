"""Isolated stdlib faults for the qualification wrapper, never its numerics.

All authority/files/processes/numerical imports are synthetic. Run only under a
registered one-core metadata fixture allowance. No live campaign state is read
by a function under test; the outer bounded launcher owns the final report.
"""
from contextlib import ExitStack
from pathlib import Path
from types import ModuleType,SimpleNamespace
from unittest import mock
import hashlib
import json
import os
import sys
import tempfile
import unittest

from . import common,durable_common,architecture_resources
from . import architecture_qualification_runner_v1 as runner


SOURCE_BINDINGS=[common.bind(m.__file__) for m in (common,durable_common,architecture_resources,runner)]
RUNNER_BYTES=Path(runner.__file__).read_bytes()


class Scalar:
    def __init__(self,value):self.value=value
    def __mul__(self,value):return Scalar(self.value*value)
    def item(self):return self.value


class RunnerFixture(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        base=Path(os.environ['STRUCTURED_FIXTURE_TMPDIR'])
        assert base.is_absolute() and base==base.resolve()
        self.temp=Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix='runner-',dir=base)))
        self.root=self.temp/'root';self.repo=self.temp/'repo';self.package=self.repo/'experiments/structured_basemap_20261031'
        for p in (self.root/'registrations',self.root/'reviews',self.root/'jobs',self.root/'specs',self.root/'queue/cpu',self.root/'queue/gpu',self.root/'phase-b/probe',self.package,self.repo/'basemap'):
            p.mkdir(parents=True,exist_ok=True)
        self.runner_file=self.package/'architecture_qualification_runner_v1.py';self.runner_file.write_bytes(RUNNER_BYTES)
        for module in ['operations_b_v1',*(v[0] for v in runner.SUITES.values())]:(self.package/(module+'.py')).write_text('# Synthetic identity; never imported.\n')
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
        controller_source=self.bind(self.package/'operations_b_v1.py')
        controller=self.write(self.root/'reviews/controller.json',dict(status='passed',unresolved_material_objections=[],controller_source=controller_source))
        baseline=self.write(self.root/'registrations/storage.json',dict(controls_review=review,controls_completion=completion))
        authority=self.write(self.root/'registrations/authority.json',dict(compatible_ancestor_authorities=[]))
        transition_review=self.write(self.root/'reviews/transition.json',dict(status='passed',unresolved_material_objections=[],controls_review=review,controller_review=controller,controller_source=controller_source))
        receipt=self.write(self.root/'registrations/transition.json',dict(status='reviewed_transition_committed',phase='B',review=transition_review,controls_completion=completion,storage_baseline=baseline,architecture_authority=authority))
        self.state=dict(phase_a_complete=True,phase_b_numerical_authorized=True,controls_completion=completion,controls_review=review,
                        controller_review=controller,phase_b_storage_baseline=baseline,architecture_authority=authority,phase_transition=receipt)
        self.write(self.root/'state.json',self.state)
        self.request=dict(status='registered',phase='B',task_id=self.ident,output=str(self.output),
                          project_import_roots=[str(self.repo/'basemap'),str(self.repo/'experiments')],suites=[dict(name='p4',backend='cpu')])
        request_binding=self.write(self.request_path,self.request)
        self.spec=dict(id=self.ident,phase='B',kind='qualification',gpu=False,qualification_request=request_binding,
                       argv=['/synthetic/python','-B','-m',common.MODULE+'.architecture_qualification_runner_v1',str(self.request_path)],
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

    def stubs(self,behavior=None,mutation=None,*,denorm_supported=True):
        behavior=behavior or {};pools=[dict(num_threads=1,internal_api='fixture')];clamps=[]
        numpy=ModuleType('numpy');numpy.__version__='metadata-stub';numpy.random=SimpleNamespace(seed=lambda _:None)
        torch=ModuleType('torch');torch.__version__='metadata-stub';torch.version=SimpleNamespace(cuda=None);torch.float32='torch.float32'
        torch.backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),cudnn=SimpleNamespace(allow_tf32=True,benchmark=True))
        values=dict(threads=1,interop=1,dtype=torch.float32,deterministic=False)
        torch.set_num_threads=lambda n:values.update(threads=n);torch.get_num_threads=lambda:values['threads']
        torch.set_num_interop_threads=lambda n:values.update(interop=n);torch.get_num_interop_threads=lambda:values['interop']
        torch.set_default_dtype=lambda d:values.update(dtype=d);torch.get_default_dtype=lambda:values['dtype']
        torch.use_deterministic_algorithms=lambda enabled:values.update(deterministic=enabled)
        torch.are_deterministic_algorithms_enabled=lambda:values['deterministic']
        torch.set_flush_denormal=lambda _:denorm_supported;torch.manual_seed=lambda _:None
        torch.tensor=lambda value,**kwargs:Scalar(value)
        torch.cuda=SimpleNamespace(init=lambda:None,reset_peak_memory_stats=lambda:None,synchronize=lambda:None,get_device_name=lambda _:'stub',max_memory_allocated=lambda:0,max_memory_reserved=lambda:0)
        pool=ModuleType('threadpoolctl');pool.threadpool_info=lambda:[dict(v) for v in pools]
        class Clamp:
            def __init__(self,limits):
                self.old=pools[0]['num_threads'];pools[0]['num_threads']=limits;clamps.append(self)
            def __enter__(self):return self
            def __exit__(self,*args):pools[0]['num_threads']=self.old
        pool.threadpool_limits=Clamp
        self.stack.enter_context(mock.patch.dict(sys.modules,{'numpy':numpy,'torch':torch,'threadpoolctl':pool}))
        def imported(name):
            short=next(key for key,definition in runner.SUITES.items() if name==common.MODULE+'.'+definition[0])
            if mutation:mutation(short,torch,values,pools)
            function=behavior.get(short,lambda *args:dict(status='passed',stub=True))
            return SimpleNamespace(__name__=name,__file__=str(self.package/(runner.SUITES[short][0]+'.py')),**{runner.SUITES[short][1]:function})
        self.stack.enter_context(mock.patch.object(runner,'importlib',SimpleNamespace(import_module=imported,
            metadata=SimpleNamespace(version=lambda _:'metadata-stub',PackageNotFoundError=LookupError))))
        return torch,values,pools,clamps

    def test_authorized_metadata_path_calls_exact_admission_interfaces(self):
        result=runner.authorize(self.request_path)
        self.assertEqual(result[0],self.spec);self.assertEqual(result[1],self.request)
        self.assertEqual(self.resource_calls,['admitted_membership','review_allowlist','authority']);self.assertFalse(self.output.exists())

    def test_fixture_confinement_rejects_parent_alias_and_symlink_escape(self):
        outside=Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix='owned-outside-',dir=self.temp.parent)))
        alias=self.temp/'escape';alias.symlink_to(outside,target_is_directory=True)
        for path in (self.root/'..'/'root/state.json',alias/'unused.json',outside/'unused.json'):
            with self.subTest(path=path),self.assertRaisesRegex(AssertionError,'external/noncanonical'):self.confined(path)

    def test_false_a_flags_cannot_reach_admission(self):
        for key in ('phase_a_complete','phase_b_numerical_authorized'):
            self.write(self.root/'state.json',dict(self.state,**{key:False}))
            with self.subTest(key=key),self.assertRaisesRegex(RuntimeError,'All controls'):runner.authorize(self.request_path)
        self.assertEqual(self.resource_calls,[])

    def test_incomplete_controls_and_review_mismatch_fail(self):
        self.edit_bound(self.state,'controls_completion',lambda v:v.update(all_four_cells_and_required_analyses_complete=False))
        self.write(self.root/'state.json',self.state)
        with self.assertRaisesRegex(RuntimeError,'completion barrier'):runner.authorize(self.request_path)
        self.edit_bound(self.state,'controls_completion',lambda v:v.update(all_four_cells_and_required_analyses_complete=True,changed=True))
        self.write(self.root/'state.json',self.state)
        with self.assertRaisesRegex(RuntimeError,'completion/review join'):runner.authorize(self.request_path)

    def test_transition_and_controller_join_changes_fail(self):
        receipt=self.read(self.state['phase_transition']['path'])
        receipt['storage_baseline']=self.state['controls_completion']
        self.state['phase_transition']=self.write(self.state['phase_transition']['path'],receipt)
        with self.assertRaisesRegex(RuntimeError,'Transition witness differs'):runner.transition_witness(self.state)
        receipt['storage_baseline']=self.state['phase_b_storage_baseline'];self.state['phase_transition']=self.write(self.state['phase_transition']['path'],receipt)
        self.edit_bound(self.state,'controller_review',lambda v:v.update(status='failed'))
        with self.assertRaisesRegex(RuntimeError,'Transition review differs'):runner.transition_witness(self.state)

    def test_only_explicit_compatible_authority_descendant_is_accepted(self):
        previous=self.state['architecture_authority']
        self.state['architecture_authority']=self.write(self.root/'registrations/successor.json',dict(compatible_ancestor_authorities=[]))
        with self.assertRaisesRegex(RuntimeError,'does not descend'):runner.transition_witness(self.state)
        self.state['architecture_authority']=self.write(self.root/'registrations/successor.json',dict(compatible_ancestor_authorities=[dict(policy=previous)]))
        runner.transition_witness(self.state)

    def test_bytecode_or_optimized_python_is_rejected(self):
        self.fake_sys.dont_write_bytecode=False
        with self.assertRaisesRegex(ValueError,'python -B'):runner.authorize(self.request_path)
        self.fake_sys.dont_write_bytecode=True;self.fake_sys.flags.optimize=1
        with self.assertRaisesRegex(ValueError,'nonoptimized'):runner.authorize(self.request_path)

    def test_unowned_or_changed_running_identity_fails(self):
        self.fake_os.environ['STRUCTURED_JOB_ID']='A-wrong'
        with self.assertRaisesRegex(RuntimeError,'phase-B task identity'):runner.authorize(self.request_path)
        self.fake_os.environ['STRUCTURED_JOB_ID']=self.ident
        for field,value in [('status','complete'),('phase','A'),('id','B-other')]:
            self.write(self.job/'state.json',dict(self.live,**{field:value}))
            with self.subTest(field=field),self.assertRaisesRegex(RuntimeError,'task/spec identity'):runner.authorize(self.request_path)

    def test_queue_and_copied_spec_mismatches_fail(self):
        self.write(self.root/'specs/spec.json',dict(self.spec,kind='production'))
        with self.assertRaisesRegex(AssertionError,'Changed fixture binding'):runner.authorize(self.request_path)
        self.write(self.root/'queue/cpu'/(self.ident+'.json'),dict(spec=self.bind(self.root/'specs/spec.json')))
        with self.assertRaisesRegex(RuntimeError,'Queued qualification changed'):runner.authorize(self.request_path)
        self.save_spec();self.write(self.job/'spec.json',dict(self.spec,kind='production'))
        with self.assertRaisesRegex(RuntimeError,'task/spec identity'):runner.authorize(self.request_path)

    def test_request_must_be_bound_exactly_and_registered(self):
        self.spec['qualification_request']=dict(self.spec['qualification_request'],sha256='0'*64);self.save_spec()
        with self.assertRaisesRegex(RuntimeError,'request must be bound'):runner.authorize(self.request_path)
        self.save_request();self.request['status']='draft';self.save_request()
        with self.assertRaisesRegex(ValueError,'frozen qualification request'):runner.authorize(self.request_path)

    def test_thread_visibility_and_precision_environment_are_required(self):
        for key,value in [('OMP_NUM_THREADS','2'),('CUDA_VISIBLE_DEVICES','0'),('NVIDIA_TF32_OVERRIDE','1'),('CUBLAS_WORKSPACE_CONFIG','bad')]:
            original=self.fake_os.environ[key];self.fake_os.environ[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):runner.authorize(self.request_path)
            self.fake_os.environ[key]=original

    def test_unknown_duplicate_and_unreserved_gpu_suites_fail(self):
        for suites in ([dict(name='unknown',backend='cpu')],[dict(name='p4',backend='cpu')]*2,
                       [dict(name='rank',backend='cuda:0')],[dict(name='p4',backend='cuda:0')]):
            self.request['suites']=suites;self.save_request()
            with self.subTest(suites=suites),self.assertRaises(ValueError):runner.authorize(self.request_path)

    def test_output_evidence_and_atomic_parent_scope_are_protected(self):
        self.output.write_text('{}')
        with self.assertRaisesRegex(ValueError,'New exact'):runner.authorize(self.request_path)
        self.output.unlink();self.spec['disk_paths']=[str(self.output)];self.save_spec()
        with self.assertRaisesRegex(ValueError,'write ownership'):runner.authorize(self.request_path)

    def test_p1_scratch_cannot_alias_report_or_another_suite(self):
        for scratch in (self.output,self.output.parent):
            self.request['suites']=[dict(name='p1',backend='cpu',scratch=str(scratch))];self.save_request()
            with self.subTest(scratch=scratch),self.assertRaisesRegex(ValueError,'overlap|New owned'):runner.authorize(self.request_path)
        self.spec['gpu']=True;self.fake_os.environ['CUDA_VISIBLE_DEVICES']='0'
        scratch=self.output.parent/'new-scratch'
        self.request['suites']=[dict(name='p1',backend=backend,scratch=str(scratch)) for backend in ('cpu','cuda:0')];self.save_request()
        with self.assertRaisesRegex(ValueError,'overlap'):runner.authorize(self.request_path)

    def test_source_hash_unbound_file_and_symlink_fail(self):
        path=self.package/'p4_qualification_v1.py';old=path.read_bytes();path.write_bytes(b'changed')
        with self.assertRaisesRegex(AssertionError,'Changed fixture binding'):runner.check_sources(self.spec,self.request)
        path.write_bytes(old);extra=self.repo/'basemap/new.py';extra.write_text('# new')
        with self.assertRaisesRegex(ValueError,'Unbound project import'):runner.check_sources(self.spec,self.request)
        extra.unlink();extra.symlink_to(path)
        with self.assertRaisesRegex(ValueError,'symlink'):runner.check_sources(self.spec,self.request)

    def test_namespace_origin_and_search_path_are_bound(self):
        self.fake_sys.modules={'basemap':SimpleNamespace(__file__=None,__path__=[str(self.repo/'basemap')])}
        runner.check_sources(self.spec,self.request)
        self.fake_sys.modules={'basemap.poison':SimpleNamespace(__file__=str(self.temp/'foreign.py'))}
        with self.assertRaisesRegex(ValueError,'origin'):runner.check_sources(self.spec,self.request)
        self.fake_sys.modules={'basemap':SimpleNamespace(__file__=None,__path__=[str(self.temp)])}
        with self.assertRaisesRegex(ValueError,'search path'):runner.check_sources(self.spec,self.request)

    def test_live_pid_start_group_affinity_and_argv_witnesses(self):
        for pid,key,value in [(400,'start_ticks',91),(401,'pgrp',999),(401,'state','Z')]:
            old=self.processes[pid][key];self.processes[pid][key]=value
            with self.subTest(pid=pid,key=key),self.assertRaisesRegex(RuntimeError,'process identity'):runner.launch_witness(self.job,self.read(self.job/'state.json'),self.spec,self.request_path)
            self.processes[pid][key]=old
        self.fake_os.sched_getaffinity=lambda _:{8}
        with self.assertRaisesRegex(RuntimeError,'group/affinity'):runner.launch_witness(self.job,self.live,self.spec,self.request_path)
        self.fake_os.sched_getaffinity=lambda _:{7};self.actual_command=['wrong']
        with self.assertRaisesRegex(RuntimeError,'exact admitted'):runner.launch_witness(self.job,self.live,self.spec,self.request_path)

    def test_descendant_requires_actual_child_ancestry(self):
        self.fake_os.getpid=lambda:402;self.processes[402]=dict(pid=402,state='S',ppid=401,pgrp=401,start_ticks=101)
        runner.launch_witness(self.job,self.live,self.spec,self.request_path)
        self.processes[402]['ppid']=1
        with self.assertRaisesRegex(RuntimeError,'child ancestry'):runner.launch_witness(self.job,self.live,self.spec,self.request_path)

    def test_child_publication_race_is_bounded(self):
        live=dict(self.live,child=None)
        with mock.patch.object(runner,'time',SimpleNamespace(monotonic=mock.Mock(side_effect=[0.,.01]),sleep=lambda _:None)):
            runner.launch_witness(self.job,live,self.spec,self.request_path)
        with mock.patch.object(runner,'time',SimpleNamespace(monotonic=mock.Mock(side_effect=[0.,3.]),sleep=lambda _:None)):
            with self.assertRaisesRegex(RuntimeError,'publication missing'):runner.launch_witness(self.job,live,self.spec,self.request_path)

    def test_gpu_requires_correct_task_lease(self):
        self.spec['gpu']=True;self.fake_os.environ['CUDA_VISIBLE_DEVICES']='0';self.save_spec()
        parent=ModuleType('basemap');parent.__path__=[str(self.repo/'basemap')]
        lease=ModuleType('basemap.run_controller');lease.require_active_lease=mock.Mock(side_effect=RuntimeError('No inherited lease'))
        with mock.patch.dict(sys.modules,{'basemap':parent,'basemap.run_controller':lease}):
            with self.assertRaisesRegex(RuntimeError,'No inherited lease'):runner.authorize(self.request_path)
            lease.require_active_lease.side_effect=None;lease.require_active_lease.return_value=dict(controller_id='another-task')
            with self.assertRaisesRegex(RuntimeError,'another task'):runner.authorize(self.request_path)
            lease.require_active_lease.return_value=dict(controller_id='structured-'+self.ident);runner.authorize(self.request_path)

    def test_stub_run_persists_complete_exact_requested_roster(self):
        self.request['suites'].append(dict(name='m2',backend='cpu'));self.save_request();self.stubs()
        runner.run(self.request_path);result=self.read(self.output)
        self.assertEqual(result['status'],'complete');self.assertEqual([s['name'] for s in result['suites']],['p4','m2'])
        self.assertEqual(result['request'],self.bind(self.request_path));self.assertEqual(result['torch_peak_allocated_bytes'],0)

    def test_failed_suite_preserves_passed_subset_and_active_identity(self):
        self.request['suites'].append(dict(name='m2',backend='cpu'));self.save_request()
        def fail(*args):raise ValueError('Injected fixture failure')
        self.stubs(dict(m2=fail))
        with self.assertRaisesRegex(ValueError,'Injected fixture failure'):runner.run(self.request_path)
        result=self.read(self.output);self.assertEqual(result['status'],'failed')
        self.assertEqual([s['name'] for s in result['suites']],['p4']);self.assertEqual(result['active_suite'],dict(name='m2',backend='cpu'))

    def test_nonfinite_json_result_never_becomes_passed_subset(self):
        self.stubs(dict(p4=lambda *_:dict(status='passed',invalid=float('nan'))))
        with self.assertRaises(ValueError):runner.run(self.request_path)
        self.assertEqual(self.read(self.output)['status'],'failed');self.assertEqual(self.read(self.output)['suites'],[])

    def test_known_import_mutation_is_repaired_and_clamp_persists(self):
        self.request['suites'].append(dict(name='m2',backend='cpu'));self.save_request();import_entries=[];fixture_entries=[]
        def mutation(name,torch,values,pools):
            self.assertEqual(pools[0]['num_threads'],1)
            self.assertTrue(all(self.fake_os.environ[key]=='1' for key in runner.THREAD_KEYS));import_entries.append(name)
            self.fake_os.environ.update(OMP_NUM_THREADS='32',MKL_NUM_THREADS='32');pools[0]['num_threads']=32
        def fixture(*args):
            self.assertEqual(pools[0]['num_threads'],1)
            self.assertTrue(all(self.fake_os.environ[key]=='1' for key in runner.THREAD_KEYS));fixture_entries.append(True)
            return dict(status='passed')
        _,_,pools,clamps=self.stubs(dict(p4=fixture,m2=fixture),mutation=mutation);runner.run(self.request_path)
        result=self.read(self.output);self.assertEqual(result['status'],'complete');self.assertEqual(pools[0]['num_threads'],1)
        self.assertEqual(import_entries,['p4','m2']);self.assertEqual(len(fixture_entries),2)
        self.assertEqual(len(clamps),2);self.assertEqual(len(result['environment']['restored_known_import_side_effects']),2)

    def test_unknown_import_mutation_fails_before_fixture(self):
        called=[]
        def mutation(*args):self.fake_os.environ['OPENBLAS_NUM_THREADS']='32'
        self.stubs(dict(p4=lambda *_:called.append(True)),mutation)
        with self.assertRaisesRegex(RuntimeError,'Unknown numerical import'):runner.run(self.request_path)
        self.assertEqual(called,[]);self.assertEqual(self.read(self.output)['status'],'failed')

    def test_changed_post_suite_precision_is_not_success(self):
        torch,_,_,_=self.stubs()
        def fixture(*args):torch.backends.cuda.matmul.allow_tf32=True;return dict(status='passed')
        with mock.patch.object(runner.importlib,'import_module',return_value=SimpleNamespace(__name__='stub',__file__=str(self.package/'p4_qualification_v1.py'),run_fixture_suite=fixture)):
            with self.assertRaisesRegex(RuntimeError,'precision/determinism'):runner.run(self.request_path)
        self.assertEqual(self.read(self.output)['suites'],[])

    def test_unsupported_denormal_control_fails_before_suites(self):
        self.stubs(denorm_supported=False)
        with self.assertRaisesRegex(RuntimeError,'denormal-mode'):runner.run(self.request_path)
        self.assertEqual(self.read(self.output)['status'],'failed');self.assertEqual(self.read(self.output)['suites'],[])

    def test_new_source_created_by_fixture_invalidates_success(self):
        def fixture(*args):(self.repo/'basemap/late.py').write_text('# unreviewed');return dict(status='passed')
        self.stubs(dict(p4=fixture))
        with self.assertRaisesRegex(ValueError,'Unbound project import'):runner.run(self.request_path)
        self.assertEqual(self.read(self.output)['status'],'failed');self.assertEqual(self.read(self.output)['suites'],[])

    def test_interrupted_terminal_write_leaves_durable_incomplete_subset(self):
        self.request['suites'].append(dict(name='m2',backend='cpu'));self.save_request();self.stubs()
        original=self.write
        def interrupted(path,value):
            if value.get('active_suite',{} ) and value['active_suite']['name']=='m2':raise OSError('Injected loss of terminal writer')
            return original(path,value)
        with mock.patch.object(runner,'write',side_effect=interrupted):
            with self.assertRaisesRegex(OSError,'terminal writer'):runner.run(self.request_path)
        result=self.read(self.output);self.assertEqual(result['status'],'running');self.assertEqual([s['name'] for s in result['suites']],['p4'])
        self.assertFalse((self.output.parent/'complete.json').exists())


def main(destination):
    assert sys.dont_write_bytecode and not sys.flags.optimize
    assert Path(destination).is_absolute() and Path(destination).is_relative_to(common.ROOT/'reports')
    forbidden=('torch','numpy','scipy','sklearn','numba')
    assert not any(name in sys.modules for name in forbidden)
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(RunnerFixture)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    assert not any(name in sys.modules for name in forbidden)
    value=dict(status='passed' if result.wasSuccessful() else 'failed',tests_run=result.testsRun,
        failures=[dict(test=str(test),traceback=trace) for test,trace in result.failures+result.errors],
        source_bindings=SOURCE_BINDINGS+[common.bind(__file__)],
        scope='Isolated stdlib authority/process/import-state/failure control flow only. Numerical packages are in-memory metadata stubs. No live A state, source array, GPU lease, actual numerical suite or native environment behavior is qualified. Interrupted-write fixture covers durable incomplete state; actual SIGKILL/lifecycle remains the separately qualified controller contract.')
    durable_common.write(destination,value)
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':raise SystemExit(main(sys.argv[1]))
