"""UNEXECUTED stdlib-only stage boundary faults; never stage numerics.

All task/data/process authority is confined to small synthetic temporary files.
Reuse reviewed runner-fixture isolation, while exercising the actual context,
metadata callback and completed-producer resolver. A registered bounded
metadata launcher is required; this file grants no execution authority.
"""
from pathlib import Path
from types import ModuleType
from unittest import mock
import copy
import os
import sys
import unittest

from . import common,durable_common,architecture_resources
from . import architecture_qualification_runner_v3 as runner
from . import architecture_stage_context_v1 as context,p1_pipeline_v1 as pipeline
from . import test_architecture_qualification_runner_v3 as isolation


SOURCE_BINDINGS=[common.bind(module.__file__) for module in
    (common,durable_common,architecture_resources,runner,context,pipeline,isolation)]
CONTEXT_BYTES=Path(context.__file__).read_bytes()
PIPELINE_BYTES=Path(pipeline.__file__).read_bytes()


class StageFixture(isolation.RunnerMigrationFixture):
    # The two inherited migration tests ran under their separate registration;
    # their request schema is not this new stage schema.
    test_valid_v3_join_and_exact_cli_migration=None
    test_independent_source_join_mutations=None

    def setUp(self):
        super().setUp();self.events=[]
        parent=ModuleType('basemap');parent.__path__=[]
        self.lease_module=ModuleType('basemap.run_controller')
        def forbidden_cpu_lease(*args,**kwargs):raise AssertionError('CPU metadata path must not acquire a GPU lease')
        self.lease_module.require_active_lease=forbidden_cpu_lease
        parent.run_controller=self.lease_module
        self.stack.enter_context(mock.patch.dict(sys.modules,{'basemap':parent,'basemap.run_controller':self.lease_module}))
        self.context_file=self.package/'architecture_stage_context_v1.py';self.context_file.write_bytes(CONTEXT_BYTES)
        self.pipeline_file=self.package/'p1_pipeline_v1.py';self.pipeline_file.write_bytes(PIPELINE_BYTES)
        self.root_scope=self.root/'phase-b/probe/stage';self.output=self.root_scope/'stage.json'
        self.inherited=self.temp/'inherited';self.inherited.mkdir()
        identity=dict(dataset='openalex',role_name='train_A_1000000')
        for key in ('roles','source_manifest','family_closure','components','graph','edge_manifest','edge_archive'):
            identity[key]=self.write(self.inherited/(key+'.json'),dict(synthetic=key))
        scientific=dict(p1_source_identity=identity,code_purpose='R4_fresh',code_dimensions=[2,32])
        self.card=self.write(self.root/'registrations/card.json',scientific)
        self.execution=self.write(self.root/'registrations/execution.json',dict(synthetic=True))
        self.request=dict(schema='structured-architecture-stage-v1',status='registered',phase='B',task_id=self.ident,
            operation='graph',kind='qualification',card_registration=self.card,execution_registration=self.execution,
            project_import_roots=[str(self.repo/'basemap'),str(self.repo/'experiments')],
            artifact_root=str(self.root_scope),output=str(self.output),parameters={},inputs={},
            data_inputs={key:value for key,value in identity.items() if isinstance(value,dict)})
        self.spec.update(stage_request=None,card_registration=self.card,registration=self.execution,
            dependencies=[],retained_gib_bound=.5,
            argv=['/synthetic/python','-B','-m',common.MODULE+'.p1_pipeline_v1',str(self.request_path)],
            disk_paths=[str(self.root_scope)],outputs=[str(self.output)])
        self.spec['sources']+=[self.bind(self.context_file),self.bind(self.pipeline_file),self.card,self.execution]
        self.producer_specs={}
        self.stack.enter_context(mock.patch.object(architecture_resources,'ROOT',self.root))
        self.stack.enter_context(mock.patch.object(architecture_resources,'read',self.read))
        self.stack.enter_context(mock.patch.object(architecture_resources,'checked',self.observed_checked))
        self.stack.enter_context(mock.patch.object(architecture_resources,'committed_specs',lambda extra=():self.producer_specs))
        runner.resources.producer_dependency=architecture_resources.producer_dependency
        for key,value in [('ROOT',self.root),('__file__',str(self.context_file)),('sys',self.fake_sys),('os',self.fake_os),
            ('resources',runner.resources),('bind',self.bind),('checked',self.observed_checked),('read',self.read),
            ('process',lambda pid:dict(self.processes[pid])),('Path',self.path)]:
            self.stack.enter_context(mock.patch.object(context,key,value))
        for key,value in [('ROOT',self.root),('checked',self.observed_checked),('read',self.read)]:
            self.stack.enter_context(mock.patch.object(pipeline,key,value))
        original_launch=context.launch_witness
        def launch(*args,**kwargs):
            value=original_launch(*args,**kwargs);self.events.append('launch');return value
        self.stack.enter_context(mock.patch.object(context,'launch_witness',launch))
        self.save_request()

    def observed_checked(self,binding):
        path=Path(binding['path'])
        if path.is_relative_to(self.inherited) or path.is_relative_to(self.root/'phase-b'):
            self.events.append('data:'+path.name)
        return self.checked(binding)

    def save_request(self):
        binding=self.write(self.request_path,self.request)
        self.spec['sources']=[value for value in self.spec['sources'] if value['path']!=str(self.request_path)]+[binding]
        self.spec['stage_request']=binding;self.save_spec()

    def authorize(self):
        return context.authorize(self.request_path,entrypoint=common.MODULE+'.p1_pipeline_v1',
            operations=pipeline.OPERATIONS,validate_request=pipeline.validate_stage_request)

    def no_data_read(self):self.assertFalse(any(value.startswith('data:') for value in self.events))

    def gpu_stub(self):
        self.spec['gpu']=True;self.fake_os.environ['CUDA_VISIBLE_DEVICES']='0'
        def lease(path):
            self.assertEqual(path,'/data/latent-basemap/.gpu_lease');self.events.append('lease')
            return dict(controller_id='structured-'+self.ident)
        self.lease_module.require_active_lease=lease

    def update_card(self,scientific):
        self.card=self.write(self.card['path'],scientific);self.request['card_registration']=self.card;self.spec['card_registration']=self.card
        self.spec['sources']=[value for value in self.spec['sources'] if value['path']!=self.card['path']]+[self.card]
        self.save_request()

    def code_request(self):
        self.gpu_stub();self.request['operation']='code_fit'
        self.request['parameters']=dict(purpose='R4_fresh',dimensions=[2,32],updates=192,storage='streamed')
        folder=self.root/'phase-b/producer';folder.mkdir()
        artifact=self.write(folder/'complete.json',dict(status='complete',synthetic=True))
        ident='B-synthetic-producer';job=self.root/'jobs'/ident;job.mkdir()
        spec=dict(id=ident,phase='B',outputs=[artifact['path']])
        spec_binding=self.write(self.root/'specs/producer.json',spec);self.producer_specs[ident]=spec
        receipt=dict(id=ident,phase='B',status='complete',spec=spec_binding,outputs=[artifact])
        self.producer_receipt=job/'receipt.json';self.write(self.producer_receipt,receipt)
        dependency=dict(producer_task_id=ident,path=artifact['path'],status='complete')
        self.request['inputs']={'graph':dict(role='produced',producer_dependency=dependency)}
        self.spec['dependencies']=[dependency];self.save_request();return artifact

    def test_valid_inherited_data_is_bound_without_source_snapshot(self):
        request_bytes=self.request_path.read_bytes();result=self.authorize()
        self.assertEqual(result[1],self.request);self.assertEqual(result[5],{})
        self.assertEqual(result[6]['data_inputs'],self.request['data_inputs'])
        self.assertTrue(all(value not in self.spec['sources'] for value in self.request['data_inputs'].values()))
        self.assertEqual(self.request_path.read_bytes(),request_bytes);self.assertFalse(self.root_scope.exists())
        self.assertLess(self.events.index('launch'),next(i for i,value in enumerate(self.events) if value.startswith('data:')))
        context.recheck_inputs(result[6])

    def test_controls_and_queue_joins_fail_with_refreshed_bindings(self):
        state=copy.deepcopy(self.state);completion=self.read(state['controls_completion']['path']);review=self.read(state['controls_review']['path'])
        for flag in ('phase_a_complete','phase_b_numerical_authorized'):
            self.write(self.root/'state.json',dict(state,**{flag:False}));self.events=[]
            with self.subTest(flag=flag),self.assertRaisesRegex(RuntimeError,'complete controls'):self.authorize()
            self.no_data_read()
        incomplete=self.write(state['controls_completion']['path'],dict(completion,all_four_cells_and_required_analyses_complete=False))
        rebound_review=self.write(state['controls_review']['path'],dict(review,completion=incomplete))
        self.write(self.root/'state.json',dict(state,controls_completion=incomplete,controls_review=rebound_review))
        with self.assertRaisesRegex(RuntimeError,'completion barrier'):self.authorize()
        self.write(state['controls_completion']['path'],completion)
        wrong_review=self.write(state['controls_review']['path'],dict(review,completion={'path':'synthetic-wrong','sha256':'0'*64}))
        self.write(self.root/'state.json',dict(state,controls_review=wrong_review))
        with self.assertRaisesRegex(RuntimeError,'completion barrier'):self.authorize()
        self.write(state['controls_review']['path'],review);self.write(self.root/'state.json',state)
        wrong=copy.deepcopy(self.spec);wrong['kind']='production'
        rebound=self.write(self.root/'specs/spec.json',wrong)
        self.write(self.root/'queue/cpu'/(self.ident+'.json'),dict(spec=rebound))
        with self.assertRaisesRegex(RuntimeError,'Queued stage changed'):self.authorize()
        self.save_spec();self.write(self.job/'state.json',dict(self.live,spec=wrong))
        with self.assertRaisesRegex(RuntimeError,'task/spec identity'):self.authorize()
        self.no_data_read()

    def test_lease_failures_and_invalid_ancestry_precede_data(self):
        self.code_request();correct=self.lease_module.require_active_lease
        for mode in ('wrong','missing'):
            def invalid(path):
                if mode=='missing':raise RuntimeError('Synthetic missing lease')
                return dict(controller_id='structured-B-other')
            self.lease_module.require_active_lease=invalid;self.events=[]
            with self.subTest(mode=mode),self.assertRaises(RuntimeError):self.authorize()
            self.no_data_read()
        self.lease_module.require_active_lease=correct
        self.processes[402]=dict(pid=402,state='S',ppid=1,pgrp=401,start_ticks=101)
        self.fake_os.getpid=lambda:402;self.events=[]
        with self.assertRaisesRegex(RuntimeError,'ancestry'):self.authorize()
        self.no_data_read();self.assertNotIn('lease',self.events)

    def test_producer_spec_output_and_post_resolution_faults(self):
        artifact=self.code_request();receipt=self.read(self.producer_receipt)
        original_spec=self.read(receipt['spec']['path']);original_output=self.read(artifact['path'])
        wrong_spec=self.write(receipt['spec']['path'],dict(original_spec,wrong=True))
        self.write(self.producer_receipt,dict(receipt,spec=wrong_spec))
        with self.assertRaisesRegex(AssertionError,'receipt/spec mismatch'):self.authorize()
        self.write(receipt['spec']['path'],original_spec)
        for outputs in ([],[artifact,artifact]):
            self.write(self.producer_receipt,dict(receipt,outputs=outputs))
            with self.subTest(outputs=len(outputs)),self.assertRaisesRegex(AssertionError,'exactly one receipt-bound output'):self.authorize()
        self.write(self.producer_receipt,receipt)
        for target,original in ((receipt['spec']['path'],original_spec),(artifact['path'],original_output)):
            result=self.authorize();self.write(target,dict(original,changed=True))
            with self.subTest(post_resolution=target),self.assertRaisesRegex(AssertionError,'Changed fixture binding'):context.recheck_inputs(result[6])
            self.write(target,original)

    def test_positive_r1_production_and_callback_boundaries(self):
        self.code_request();scientific=self.read(self.card['path']);scientific.update(code_purpose='R1',code_dimensions=[32])
        self.request['parameters'].update(purpose='R1',dimensions=[32],updates=384);self.update_card(scientific)
        self.authorize()
        selection=self.write(self.root/'registrations/selection.json',dict(status='complete',synthetic=True))
        self.request['kind']=self.spec['kind']='production';self.request['parameters']['updates']=81920
        self.request['inputs']['storage_selection']=dict(role='inherited',artifact=selection);self.save_request();self.authorize()
        self.spec['gpu']=False;self.fake_os.environ['CUDA_VISIBLE_DEVICES']='';self.save_spec();self.events=[]
        with self.assertRaisesRegex(ValueError,'resource class'):self.authorize()
        self.no_data_read()
        self.spec['gpu']=True;self.fake_os.environ['CUDA_VISIBLE_DEVICES']='0'
        self.request['inputs']['storage_selection']['artifact']=self.request['data_inputs']['roles'];self.save_request();self.events=[]
        with self.assertRaisesRegex(ValueError,'registered metadata record'):self.authorize()
        self.no_data_read()

    def test_future_output_resolves_exact_receipt_and_preserves_request(self):
        artifact=self.code_request();before=self.request_path.read_bytes();result=self.authorize()
        self.assertEqual(result[5],{'graph':artifact})
        witness=result[6]['inputs']['graph']
        self.assertEqual(witness['declared'],self.request['inputs']['graph'])
        self.assertEqual(witness['producer_receipt'],self.bind(self.producer_receipt))
        self.assertEqual(witness['producer_spec'],self.read(self.producer_receipt)['spec'])
        self.assertEqual(self.request_path.read_bytes(),before);context.recheck_inputs(result[6])

    def test_gpu_lease_precedes_data_reads(self):
        self.code_request();self.authorize()
        self.assertLess(self.events.index('launch'),self.events.index('lease'))
        self.assertLess(self.events.index('lease'),next(i for i,value in enumerate(self.events) if value.startswith('data:')))

    def test_extra_or_replacement_scientific_data_rejected_before_reads(self):
        original=copy.deepcopy(self.request['data_inputs'])
        wrong=self.write(self.inherited/'protected-sentinel.json',dict(never_read=True))
        for mode in ('extra','replacement'):
            self.request['data_inputs']=copy.deepcopy(original)
            self.request['data_inputs']['extra' if mode=='extra' else 'components']=wrong;self.save_request();self.events=[]
            with self.subTest(mode=mode),self.assertRaisesRegex(ValueError,'scientific data identity'):self.authorize()
            self.no_data_read()

    def test_wrong_preparation_input_rejected_before_reads(self):
        self.request['inputs']={'extra':dict(role='inherited',artifact=self.request['data_inputs']['roles'])};self.save_request()
        with self.assertRaisesRegex(ValueError,'Preparation roster'):self.authorize()
        self.no_data_read()

    def test_wrong_horizon_rejected_before_reads(self):
        self.code_request();self.request['parameters']['updates']=384;self.save_request()
        with self.assertRaisesRegex(ValueError,'horizon'):self.authorize()
        self.no_data_read()

    def test_historical_single_arm_reuse_rejected_before_reads(self):
        self.code_request();self.request['parameters']['dimensions']=[2];self.save_request()
        with self.assertRaisesRegex(ValueError,'code-arm roster'):self.authorize()
        self.no_data_read()

    def test_first_probe_retention_path_is_blocked_before_reads(self):
        self.code_request();self.spec['retained_gib_bound']=64/1024;self.save_spec()
        with self.assertRaisesRegex(ValueError,'scratch/retirement'):self.authorize()
        self.no_data_read()

    def test_wrong_exact_command_precedes_data_reads(self):
        self.actual_command=['/synthetic/python','-m','unregistered']
        with self.assertRaisesRegex(RuntimeError,'exact admitted'):self.authorize()
        self.no_data_read()

    def test_wrong_thread_environment_precedes_data_reads(self):
        self.fake_os.environ['OMP_NUM_THREADS']='2'
        with self.assertRaisesRegex(ValueError,'thread policy'):self.authorize()
        self.no_data_read()

    def test_graph_cannot_bypass_producer_as_inherited(self):
        artifact=self.code_request();self.request['inputs']['graph']=dict(role='inherited',artifact=artifact);self.save_request()
        with self.assertRaisesRegex(ValueError,'completed B producer'):self.authorize()
        self.no_data_read()

    def test_future_dependency_must_be_in_admitted_spec(self):
        self.code_request();self.spec['dependencies']=[];self.save_spec()
        with self.assertRaisesRegex(ValueError,'Missing producer dependency'):self.authorize()

    def test_incomplete_producer_receipt_cannot_resolve(self):
        self.code_request();receipt=self.read(self.producer_receipt);receipt['status']='running';self.write(self.producer_receipt,receipt)
        with self.assertRaisesRegex(AssertionError,'complete terminal receipt'):self.authorize()

    def test_changed_producer_bytes_cannot_resolve(self):
        artifact=self.code_request();self.write(artifact['path'],dict(status='complete',changed=True))
        with self.assertRaisesRegex(AssertionError,'Changed fixture binding'):self.authorize()

    def test_post_stage_input_mutation_fails_recheck(self):
        result=self.authorize();self.write(self.request['data_inputs']['components']['path'],dict(changed=True))
        with self.assertRaisesRegex(AssertionError,'Changed fixture binding'):context.recheck_inputs(result[6])

    def test_post_stage_producer_receipt_mutation_fails_recheck(self):
        self.code_request();result=self.authorize();receipt=self.read(self.producer_receipt);receipt['changed']=True;self.write(self.producer_receipt,receipt)
        with self.assertRaisesRegex(AssertionError,'Changed fixture binding'):context.recheck_inputs(result[6])

    def test_post_stage_request_mutation_fails_recheck(self):
        result=self.authorize();changed=dict(self.request,changed=True);self.write(self.request_path,changed)
        with self.assertRaisesRegex(AssertionError,'Changed fixture binding'):context.recheck_inputs(result[6])

    def test_output_cannot_equal_root_or_own_descendant_file(self):
        self.request['output']=str(self.root_scope);self.spec['outputs']=[str(self.root_scope)];self.save_request()
        with self.assertRaisesRegex(ValueError,'result path'):self.authorize()
        self.request['output']=str(self.output);self.spec['outputs']=[str(self.output),str(self.output/'collision')];self.save_request()
        with self.assertRaisesRegex(ValueError,'collide'):self.authorize()
        self.no_data_read()

    def test_inherited_alias_rejected_even_when_frozen_in_card(self):
        original=self.request['data_inputs']['components'];alias=self.inherited/'alias.json';alias.symlink_to(original['path'])
        bad=dict(path=str(alias),sha256=original['sha256']);self.request['data_inputs']['components']=bad
        scientific=self.read(self.card['path']);scientific['p1_source_identity']['components']=bad
        self.card=self.write(self.card['path'],scientific);self.request['card_registration']=self.card;self.spec['card_registration']=self.card
        self.spec['sources']=[value for value in self.spec['sources'] if value['path']!=self.card['path']]+[self.card];self.save_request()
        with self.assertRaisesRegex(ValueError,'not canonical'):self.authorize()


def main(destination):
    forbidden={'torch','numpy','scipy','sklearn','numba'}
    if sys.flags.optimize or not sys.dont_write_bytecode:raise RuntimeError('Ordinary nonoptimized python -B required')
    if any(name.split('.')[0] in forbidden for name in sys.modules):raise RuntimeError('Numerical import before metadata fixtures')
    destination=Path(destination)
    if not destination.is_absolute() or not destination.is_relative_to(common.ROOT/'reports'):raise ValueError('Registered report location required')
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(StageFixture);result=unittest.TextTestRunner(verbosity=2).run(suite)
    if any(name.split('.')[0] in forbidden for name in sys.modules):raise RuntimeError('Numerical import during metadata fixtures')
    durable_common.immutable(destination,dict(status='passed' if result.wasSuccessful() else 'failed',tests_run=result.testsRun,
        failures=[dict(test=str(test),traceback=trace) for test,trace in result.failures+result.errors],
        source_bindings=SOURCE_BINDINGS+[common.bind(__file__)],completed_utc=common.now(),
        scope='Isolated metadata stage/request/producer/input recheck faults only; no model/sampler/scorer/numerical qualification or live phase transition.'))
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':raise SystemExit(main(sys.argv[1]))
