"""UNEXECUTED isolated stdlib probe-boundary/orchestration faults.

Numerical calls below are explicit inert test doubles. This suite cannot
qualify a model, event sampler, array adapter, scorer or real resource peak.
"""
import copy
from importlib.abc import MetaPathFinder
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import tempfile
import unittest
from unittest import mock
from contextlib import ExitStack

from . import common,durable_common,architecture_resources
from . import architecture_qualification_runner_v3 as runner
from . import architecture_stage_context_v3 as context,p1_cost_probe_v2 as probe
from . import architecture_pilot_storage_v1 as storage
from . import test_architecture_stage_context_v1 as prior

SOURCE_BINDINGS=[common.bind(module.__file__) for module in
    (common,durable_common,architecture_resources,runner,context,probe,storage,prior)]
CONTEXT_BYTES=Path(context.__file__).read_bytes()
PROBE_BYTES=Path(probe.__file__).read_bytes()


class ProbeContextFixture(prior.StageFixture):
    def setUp(self):
        super().setUp()
        self.context_file=self.package/'architecture_stage_context_v3.py';self.context_file.write_bytes(CONTEXT_BYTES)
        self.probe_file=self.package/'p1_cost_probe_v2.py';self.probe_file.write_bytes(PROBE_BYTES)
        self.scratch=self.root/'phase-b/probe/scratch'
        self.score=self.write(self.root/'registrations/scoring.json',dict(status='registered',code_purpose='R4_fresh',profiles=[dict(id='synthetic')]))
        scientific=self.read(self.card['path']);scientific.update(status='registered',scoring_roster=self.score)
        self.card=self.write(self.card['path'],scientific)
        self.tranche=dict(id='B-synthetic-tranche',card_id='B-synthetic-card',phase='B',ordinal=1,
            gpu_seconds_cap=360,cpu_seconds_cap=3600,wall_seconds_cap=1800,
            owned_scratch_directories=[str(self.scratch)],owned_retained_paths=[str(self.root_scope)])
        self.execution=self.write(self.execution['path'],dict(qualification_tranche=self.tranche))
        self.request.update(operation='code_storage_probe',card_registration=self.card,execution_registration=self.execution,
            scratch_root=str(self.scratch),disposable_scratch_components=list(probe.COMPONENTS),
            parameters=dict(purpose='R4_fresh',dimensions=[2,32],updates=192,storage_order=['streamed','compact'],
                construction_chunks=[4096,20000],gather_rows=[1,32,256,1024,4096,18432],cleanup_seconds=90))
        self.spec.update(card_id=self.tranche['card_id'],tranche_id=self.tranche['id'],card_registration=self.card,registration=self.execution,
            workers=1,seconds=340,gpu_seconds_bound=360,cpu_seconds_bound=390,memory_gib=4,device_gib=4,
            argv=['/synthetic/python','-B','-m',common.MODULE+'.p1_cost_probe_v2',str(self.request_path)],
            disk_paths=[str(self.root_scope),str(self.scratch)])
        replacements={v['path']:v for v in [self.card,self.execution,self.score,self.bind(self.context_file),self.bind(self.probe_file)]}
        self.spec['sources']=[v for v in self.spec['sources'] if v['path'] not in replacements]+list(replacements.values())
        for key,value in [('ROOT',self.root),('__file__',str(self.context_file)),('sys',self.fake_sys),('os',self.fake_os),
            ('resources',runner.resources),('bind',self.bind),('checked',self.observed_checked),('read',self.read),
            ('process',lambda pid:dict(self.processes[pid])),('Path',self.path)]:
            self.stack.enter_context(mock.patch.object(context,key,value))
        for key,value in [('ROOT',self.root),('checked',self.observed_checked),('read',self.read)]:
            self.stack.enter_context(mock.patch.object(probe,key,value))
        original_launch=context.launch_witness
        def launch(*args,**kwargs):
            result=original_launch(*args,**kwargs);self.events.append('launch-v3');return result
        self.stack.enter_context(mock.patch.object(context,'launch_witness',launch))
        self.gpu_stub();self.save_request()

    def authorize(self):
        return context.authorize(self.request_path,entrypoint=common.MODULE+'.p1_cost_probe_v2',
            operations=probe.OPERATIONS,validate_request=probe.validate_request)

    def update_execution(self,value):
        self.execution=self.write(self.execution['path'],value);self.request['execution_registration']=self.execution
        self.spec['registration']=self.execution
        self.spec['sources']=[v for v in self.spec['sources'] if v['path']!=self.execution['path']]+[self.execution]
        self.save_request()

    def test_v3_positive_join_lease_before_inherited_reads(self):
        result=self.authorize();self.assertEqual(len(result),8);self.assertEqual(result[4],self.scratch)
        self.assertEqual(result[6],{});self.assertEqual(result[7]['data_inputs'],self.request['data_inputs'])
        self.assertLess(self.events.index('launch-v3'),self.events.index('lease'))
        self.assertLess(self.events.index('lease'),next(i for i,x in enumerate(self.events) if x.startswith('data:')))
        self.assertFalse(self.root_scope.exists());self.assertFalse(self.scratch.exists());context.recheck_inputs(result[7])

    def test_v3_controls_barrier_and_production_rejection(self):
        for key in ('phase_a_complete','phase_b_numerical_authorized'):
            self.write(self.root/'state.json',dict(self.state,**{key:False}));self.events=[]
            with self.subTest(key=key),self.assertRaises(RuntimeError):self.authorize()
            self.no_data_read()
        self.write(self.root/'state.json',self.state);self.spec['kind']='production';self.save_spec()
        with self.assertRaisesRegex(RuntimeError,'cannot execute production'):self.authorize()

    def test_v3_scratch_alias_existing_and_overlap_rejected(self):
        for bad in (self.root_scope,self.root_scope/'nested',self.root/'phase-b',self.inherited/'scratch'):
            self.request['scratch_root']=str(bad);self.save_request();self.events=[]
            with self.subTest(path=bad),self.assertRaises(ValueError):self.authorize()
            self.no_data_read()
        self.request['scratch_root']=str(self.scratch);self.scratch.mkdir(parents=True);self.save_request()
        with self.assertRaisesRegex(ValueError,'New canonical'):self.authorize()

    def test_v3_tranche_identity_and_ownership_rejected(self):
        original=copy.deepcopy(self.tranche)
        cases=[dict(original,id='different'),dict(original,card_id='different'),dict(original,phase='A'),
               dict(original,owned_scratch_directories=[str(self.root_scope.parent)]),
               dict(original,owned_retained_paths=[str(self.scratch)])]
        for item in cases:
            self.update_execution(dict(qualification_tranche=item));self.events=[]
            with self.subTest(item=item),self.assertRaises(ValueError):self.authorize()
            self.no_data_read()

    def test_v3_exact_card_parameters_are_not_mutable(self):
        original=copy.deepcopy(self.request['parameters'])
        for key,value in [('updates',128),('dimensions',[32]),('purpose','R4_reuse'),('cleanup_seconds',20),
                          ('construction_chunks',[4096]),('storage_order',['compact','streamed']),('gather_rows',[1024])]:
            self.request['parameters']=dict(original,**{key:value});self.save_request();self.events=[]
            with self.subTest(key=key),self.assertRaises(ValueError):self.authorize()
            self.no_data_read()

    def test_v3_extra_native_dependency_and_source_roster_fail(self):
        self.request['inputs']={'native_qualification':dict(role='produced')};self.save_request();self.events=[]
        with self.assertRaisesRegex(ValueError,'same disposable'):self.authorize()
        self.no_data_read();self.request['inputs']={}
        self.request['data_inputs']['extra']=self.request['data_inputs']['components'];self.save_request()
        with self.assertRaisesRegex(ValueError,'source roster'):self.authorize()
        self.no_data_read()

    def test_v3_scoring_status_purpose_and_complete_roster_required(self):
        original=self.read(self.score['path'])
        for changed in [dict(original,status='proposed'),dict(original,code_purpose='R1'),dict(original,profiles=[])]:
            self.score=self.write(self.score['path'],changed);scientific=self.read(self.card['path']);scientific['scoring_roster']=self.score
            self.spec['sources']=[v for v in self.spec['sources'] if v['path']!=self.score['path']]+[self.score]
            self.update_card(scientific);self.events=[]
            with self.subTest(changed=changed),self.assertRaisesRegex(ValueError,'scoring roster'):self.authorize()
            self.no_data_read()

    def test_v3_worker_device_and_numerical_window_bounds(self):
        original=copy.deepcopy(self.spec)
        for key,value in [('workers',2),('memory_gib',4.01),('device_gib',4.01),('seconds',120)]:
            self.spec=copy.deepcopy(original);self.spec[key]=value;self.save_spec();self.events=[]
            with self.subTest(key=key),self.assertRaises(ValueError):self.authorize()
            self.no_data_read()

    def test_v3_old_module_unbound_source_and_wrong_argv_fail(self):
        with self.assertRaisesRegex(ValueError,'Unreviewed'):context.authorize(self.request_path,
            entrypoint=common.MODULE+'.p1_cost_probe_v1',operations=probe.OPERATIONS,validate_request=probe.validate_request)
        saved=copy.deepcopy(self.spec['sources']);self.spec['sources']=[v for v in saved if v['path']!=str(self.probe_file)];self.save_spec()
        with self.assertRaisesRegex(RuntimeError,'unbound'):self.authorize()
        self.spec['sources']=saved;self.save_spec();self.actual_command=['/synthetic/python','-m','wrong']
        with self.assertRaisesRegex(RuntimeError,'exact admitted'):self.authorize()

    def test_v3_request_or_data_mutation_fails_final_recheck(self):
        result=self.authorize();original=self.read(self.request['data_inputs']['roles']['path'])
        self.write(self.request['data_inputs']['roles']['path'],dict(changed=True))
        with self.assertRaises(AssertionError):context.recheck_inputs(result[7])
        self.write(self.request['data_inputs']['roles']['path'],original)
        self.write(self.request_path,dict(self.request,changed=True))
        with self.assertRaises(AssertionError):context.recheck_inputs(result[7])

# Only this new suite's explicit methods run; old stage fixtures remain covered
# by their separate exact execution record, not counted again here.
for _name in unittest.defaultTestLoader.getTestCaseNames(prior.StageFixture):
    if _name not in ProbeContextFixture.__dict__:setattr(ProbeContextFixture,_name,None)


class ProbeOrchestrationFixture(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        directory=tempfile.TemporaryDirectory(prefix='p1-probe-metadata-',dir=os.environ['STRUCTURED_FIXTURE_TMPDIR'])
        self.stack.callback(directory.cleanup);self.root=Path(directory.name);self.retained=self.root/'phase-b/retained';self.scratch=self.root/'phase-b/scratch'
        self.ident='B-synthetic-owned-probe';self.destination=self.retained/'stage.json';self.events=[];self.handles=[]
        self.stack.callback(lambda:[handle.close() for handle in self.handles])
        self.mode=None;self.environment_calls=0;self.source_checks=0;self.input_checks=0;self.timers=[]
        self.spec=dict(id=self.ident,seconds=340,gpu_seconds_bound=360,cpu_seconds_bound=390,gpu=True,workers=1)
        self.scientific=self.write(self.root/'registrations/card.json',dict(p1_source_identity={'synthetic':'no real source'}))
        self.request=dict(task_id=self.ident,kind='qualification',artifact_root=str(self.retained),scratch_root=str(self.scratch),
            disposable_scratch_components=list(probe.COMPONENTS),card_registration=self.scientific,
            parameters=dict(cleanup_seconds=90,updates=192,dimensions=[2,32],purpose='R4_fresh',storage_order=['streamed','compact']))
        self.request_binding=self.write(self.root/'registrations/request.json',self.request)
        self.write(self.root/'jobs'/self.ident/'state.json',dict(started_utc=datetime.now(timezone.utc).isoformat()))
        self.stack.enter_context(mock.patch.object(probe,'ROOT',self.root));self.stack.enter_context(mock.patch.object(storage,'ROOT',self.root))
        self.stack.enter_context(mock.patch.object(probe,'authorize',lambda *a,**k:(self.spec,self.request,self.request_binding,
            self.retained,self.scratch,self.destination,{},dict(request=self.request_binding,inputs={},data_inputs={}))))
        self.stack.enter_context(mock.patch.object(probe,'check_sources',self.check_sources))
        self.stack.enter_context(mock.patch.object(probe,'recheck_inputs',self.recheck_inputs))
        self.stack.enter_context(mock.patch.object(probe.signal,'setitimer',lambda *args:self.timers.append(args)))
        self.stack.enter_context(mock.patch.object(probe.signal,'signal',lambda *args:None))
        self.fake_torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:None,empty_cache=lambda:None,is_initialized=lambda:False))
        package=sys.modules[probe.__package__]
        fake_modules={}
        for name in ('p1_pipeline_v1','sources','p1_source_assets_v1','p1_features_v1','p1_components','p1_training',
                     'p1_routing_assets_v1','source_storage_v1','source_storage_stream_v1','p1_qualification_v1'):
            module=ModuleType(probe.__package__+'.'+name);module.__file__=str(Path(probe.__file__).with_name(name+'.py'))
            fake_modules[module.__name__]=module;self.stack.enter_context(mock.patch.object(package,name,module,create=True))
        self.stack.enter_context(mock.patch.dict(sys.modules,fake_modules))
        pipeline=fake_modules[probe.__package__+'.p1_pipeline_v1']
        pipeline.numerical_environment=lambda spec:(SimpleNamespace(),self.fake_torch)
        pipeline.clamp_known_import_effects=lambda:(None,{})
        pipeline.environment_witness=self.environment
        fake_modules[probe.__package__+'.p1_features_v1'].validate_environment=lambda:None
        fake_modules[probe.__package__+'.sources'].Source=self.source
        fake_modules[probe.__package__+'.p1_qualification_v1'].run_fixture_suite=self.native

    def write(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,sort_keys=True)+'\n');return common.bind(path)

    def environment(self,*_):
        self.environment_calls+=1
        names=('python','torch','numpy','cuda','device','package_versions','deterministic_algorithms','torch_threads',
               'interop_threads','cpu_subnormal_probe','default_dtype','matmul_tf32','cudnn_tf32','cudnn_benchmark','thread_environment')
        value={name:'synthetic' for name in names}
        if self.mode=='environment-drift' and self.environment_calls==3:value['default_dtype']='changed'
        return value

    def check_sources(self,*_):
        self.source_checks+=1
        if self.mode=='source-drift' and self.source_checks==2:raise RuntimeError('Synthetic source drift')

    def recheck_inputs(self,*_):
        self.input_checks+=1
        if self.mode=='input-drift' and self.input_checks==2:raise RuntimeError('Synthetic input drift')

    def source(self,*_):
        self.events.append('source-construction')
        self.assertFalse((self.scratch/'native-cpu').exists());self.assertFalse((self.scratch/'native-cuda').exists())
        report=json.loads(self.destination.read_text());self.assertEqual(report['native_qualification']['status'],'complete')
        raise RuntimeError('Synthetic stop before any real source work')

    def native(self,backend,destination):
        self.events.append(backend);destination.mkdir(parents=True)
        (destination/'synthetic-model.pt').write_bytes(b'not a model; metadata fixture only')
        (destination/'accepted-packs.sha256').write_bytes(b'x'*32)
        if self.mode=='open-writer':self.handles.append((destination/'open.txt').open('w'))
        if self.mode==backend+'-failure':raise RuntimeError('Synthetic native failure on '+backend)
        if self.mode=='timeout':raise probe.ProbeLimit('Synthetic elapsed work bound')
        if self.mode=='nan-result':return dict(status='passed',value=float('nan'))
        if self.mode=='failed-status':return dict(status='failed')
        return dict(status='passed',synthetic_only=True,backend=backend)

    def execute(self):
        with self.assertRaises(SystemExit) as error:probe.run(self.request_binding['path'])
        self.assertEqual(error.exception.code,2)
        return json.loads(self.destination.read_text())

    def no_source(self,record):
        self.assertNotIn('source-construction',self.events);self.assertFalse(record['complete_card_qualification']);self.assertFalse(record['storage_selected'])

    def test_owned_both_passes_retire_before_source_and_timer_is_cumulative(self):
        record=self.execute();self.assertEqual(self.events,['cpu','cuda:0','source-construction'])
        self.assertEqual(record['native_qualification']['status'],'complete');self.assertIsNone(record['cleanup_failure'])
        self.assertEqual(record['retired_components'],['native-cpu','native-cuda']);self.assertFalse(self.scratch.exists())
        self.assertEqual(sum(args[1]>0 for args in self.timers),1)
        self.assertEqual(self.timers[0][1],record['timing_limits']['numerical_work_window_seconds'])
        self.assertEqual(self.timers[0][1],record['timing_limits']['available_before_cleanup_seconds']-90)
        self.assertEqual(self.timers[-1][1],0)
        for name in ('native-cpu','native-cuda'):
            item=record['retirement_chain']['components'][name];self.assertEqual(set(item),{'creation','evidence','intent','completion'})
            evidence=json.loads(Path(item['evidence']['path']).read_text());self.assertEqual(evidence['status'],'complete')
            self.assertTrue(evidence['writers_closed']);self.assertFalse(evidence['production_reuse_authorized'])

    def test_cpu_native_failure_preserved_before_cleanup_and_no_cuda(self):
        self.mode='cpu-failure';record=self.execute();self.no_source(record);self.assertEqual(self.events,['cpu'])
        self.assertEqual(record['failure']['active_component'],'native-cpu');self.assertFalse(self.scratch.exists())
        evidence=json.loads((self.retained/'components-evidence/native-cpu.json').read_text())
        self.assertEqual(evidence['status'],'incomplete');self.assertIn('Synthetic native failure',evidence['failure_or_limit']['message'])
        intent=json.loads((self.retained/'retirements/native-cpu/intent.json').read_text())
        self.assertEqual(len(intent['inventory']['files']),2)

    def test_cuda_native_failure_cannot_borrow_cpu_pass(self):
        self.mode='cuda:0-failure';record=self.execute();self.no_source(record);self.assertEqual(self.events,['cpu','cuda:0'])
        self.assertEqual(len(record['native_qualification']['suites']),1);self.assertNotEqual(record['native_qualification']['status'],'complete')
        self.assertFalse(self.scratch.exists())

    def test_nonfinite_or_failed_native_result_cannot_progress(self):
        self.mode='nan-result';record=self.execute();self.no_source(record);self.assertEqual(self.events,['cpu'])
        self.assertEqual(record['native_qualification']['suites'],[]);self.assertFalse(self.scratch.exists())

    def test_declared_native_failure_cannot_progress(self):
        self.mode='failed-status';record=self.execute();self.no_source(record);self.assertEqual(self.events,['cpu'])
        self.assertEqual(record['native_qualification']['suites'],[])

    def test_environment_drift_blocks_source(self):
        self.mode='environment-drift';record=self.execute();self.no_source(record)
        self.assertIn('environment changed',record['failure']['message']);self.assertFalse(self.scratch.exists())

    def test_source_drift_blocks_source(self):
        self.mode='source-drift';record=self.execute();self.no_source(record)
        self.assertIn('source drift',record['failure']['message']);self.assertFalse(self.scratch.exists())

    def test_input_drift_during_native_progression_blocks_source(self):
        self.mode='input-drift';record=self.execute();self.no_source(record)
        self.assertIn('input drift',record['failure']['message']);self.assertFalse(self.scratch.exists())

    def test_early_expired_window_runs_no_native_or_source(self):
        self.write(self.root/'jobs'/self.ident/'state.json',dict(started_utc=(datetime.now(timezone.utc)-timedelta(seconds=400)).isoformat()))
        record=self.execute();self.no_source(record);self.assertEqual(self.events,[]);self.assertEqual(record['status'],'incomplete')
        self.assertEqual(record['native_qualification']['status'],'not_started');self.assertFalse(self.scratch.exists())

    def test_timeout_during_native_uses_reserved_cleanup(self):
        self.mode='timeout';record=self.execute();self.no_source(record);self.assertEqual(record['status'],'incomplete')
        self.assertEqual(self.events,['cpu']);self.assertFalse(self.scratch.exists());self.assertIsNone(record['cleanup_failure'])

    def test_retirement_failure_never_opens_source_or_claims_closure(self):
        with mock.patch.object(storage.PilotWorkspace,'retire',side_effect=OSError('Synthetic unlink failure')):record=self.execute()
        self.no_source(record);self.assertEqual(self.events,['cpu']);self.assertTrue(self.scratch.exists())
        self.assertIsNotNone(record['cleanup_failure']);self.assertNotIn('closure',record['retirement_chain'])

    def test_create_interruption_before_acknowledgment_keeps_actual_chain(self):
        original=storage.PilotWorkspace.create
        def interrupted(workspace,name):
            original(workspace,name);raise OSError('Synthetic create return interrupted')
        with mock.patch.object(storage.PilotWorkspace,'create',interrupted):record=self.execute()
        self.no_source(record);self.assertEqual(self.events,[]);self.assertTrue((self.scratch/'native-cpu').is_dir())
        self.assertEqual(record['acknowledged_created_components'],[]);self.assertEqual(record['retired_components'],[])
        self.assertIn('creation',record['retirement_chain']['components']['native-cpu'])
        self.assertNotIn('closure',record['retirement_chain']);self.assertIsNotNone(record['cleanup_failure'])

    def test_real_partial_unlink_keeps_intent_and_never_opens_source(self):
        original=Path.unlink
        def interrupted(path,*args,**kwargs):
            if path.name=='synthetic-model.pt':raise OSError('Synthetic second-file unlink failure')
            return original(path,*args,**kwargs)
        with mock.patch.object(Path,'unlink',interrupted):record=self.execute()
        self.no_source(record);self.assertEqual(self.events,['cpu']);self.assertIsNotNone(record['cleanup_failure'])
        component=self.scratch/'native-cpu/fixture'
        self.assertFalse((component/'accepted-packs.sha256').exists());self.assertTrue((component/'synthetic-model.pt').exists())
        chain=record['retirement_chain']['components']['native-cpu'];self.assertIn('intent',chain);self.assertNotIn('completion',chain)
        intent=json.loads(Path(chain['intent']['path']).read_text());self.assertEqual(len(intent['inventory']['files']),2)
        self.assertNotIn('closure',record['retirement_chain'])

    def test_completion_write_failure_does_not_claim_full_retirement(self):
        original=storage.immutable
        def interrupted(path,value):
            if Path(path)==self.retained/'retirements/native-cpu/complete.json':raise OSError('Synthetic retirement completion failure')
            return original(path,value)
        with mock.patch.object(storage,'immutable',interrupted):record=self.execute()
        self.no_source(record);self.assertEqual(self.events,['cpu']);self.assertIsNotNone(record['cleanup_failure'])
        self.assertFalse((self.scratch/'native-cpu').exists());self.assertTrue(self.scratch.exists())
        chain=record['retirement_chain']['components']['native-cpu'];self.assertIn('intent',chain);self.assertNotIn('completion',chain)
        self.assertNotIn('closure',record['retirement_chain']);self.assertEqual(record['retired_components'],[])

    def test_evidence_persistence_failure_leaves_scratch_charged(self):
        original=probe.immutable
        def fail(path,value):
            if Path(path).parent.name=='components-evidence':raise OSError('Synthetic evidence write failure')
            return original(path,value)
        with mock.patch.object(probe,'immutable',fail):record=self.execute()
        self.no_source(record);self.assertTrue(self.scratch.exists());self.assertIsNotNone(record['cleanup_failure'])

    def test_failed_progress_write_preserves_result_in_cleanup_evidence(self):
        original=probe.write;failed=[]
        def fail_once(path,value):
            if value.get('status')=='running' and value.get('results',{}).get('native-cpu') and not failed:
                failed.append(True);raise OSError('Synthetic progress write failure')
            return original(path,value)
        with mock.patch.object(probe,'write',fail_once):record=self.execute()
        self.no_source(record);self.assertEqual(self.events,['cpu']);self.assertEqual(failed,[True])
        self.assertFalse(self.scratch.exists());self.assertIsNone(record['cleanup_failure'])
        evidence=json.loads((self.retained/'components-evidence/native-cpu.json').read_text())
        self.assertEqual(evidence['status'],'incomplete');self.assertEqual(evidence['result']['result']['status'],'passed')

    def test_live_writable_descriptor_blocks_retirement_and_source(self):
        self.mode='open-writer';record=self.execute();self.no_source(record);self.assertTrue(self.scratch.exists())
        self.assertIn('writable',record['failure']['message']);self.assertIsNotNone(record['cleanup_failure'])


def main(destination):
    forbidden={'torch','numpy','scipy','sklearn','numba'}
    if sys.flags.optimize or not sys.dont_write_bytecode:raise RuntimeError('Ordinary nonoptimized python -B required')
    if any(name.split('.')[0] in forbidden for name in sys.modules):raise RuntimeError('Numerical import before fixtures')
    destination=Path(destination)
    if not destination.is_absolute() or not destination.is_relative_to(common.ROOT/'reports'):raise ValueError('Registered report required')
    suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(cls) for cls in (ProbeContextFixture,ProbeOrchestrationFixture)])
    attempts=[]
    class BlockNumerics(MetaPathFinder):
        def find_spec(self,fullname,path=None,target=None):
            if fullname.split('.')[0] in forbidden:
                attempts.append(fullname);raise RuntimeError('Numerical imports are forbidden in metadata fixtures: '+fullname)
            return None
    # This guard remains outside every per-test sys.modules restoration.
    # Even a swallowed import failure is retained in attempts and fails the run.
    with mock.patch.object(sys,'meta_path',[BlockNumerics(),*sys.meta_path]):
        result=unittest.TextTestRunner(verbosity=2).run(suite)
    if attempts:raise RuntimeError('Forbidden numerical import attempts: '+repr(attempts))
    if any(name.split('.')[0] in forbidden for name in sys.modules):raise RuntimeError('Numerical import during fixtures')
    durable_common.immutable(destination,dict(status='passed' if result.wasSuccessful() else 'failed',tests_run=result.testsRun,
        failures=[dict(test=str(test),traceback=trace) for test,trace in result.failures+result.errors],
        source_bindings=SOURCE_BINDINGS+[common.bind(__file__)],completed_utc=common.now(),
        scope='Isolated stdlib context and fake native-call orchestration only; no numerical, array, model, sampler, scorer, cost qualification or real campaign cleanup.'))
    return 0 if result.wasSuccessful() else 1

if __name__=='__main__':raise SystemExit(main(sys.argv[1]))
