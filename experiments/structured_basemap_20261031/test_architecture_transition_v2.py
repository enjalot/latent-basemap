"""Isolated transition fault fixtures; never inspect the real A barrier.

Reuse the separately reviewed filesystem/process isolation. Synthetic169-job
records exercise the actual barrier and activation code with no numerical data.
"""
from contextlib import contextmanager
from pathlib import Path
from unittest import mock
import json
import sys
import unittest

from . import test_architecture_metadata_v2 as base
from . import common, durable_common, operations_v2 as controls
from . import operations_b_v2 as op, architecture_resources as resources
from . import architecture_admit_v2 as admission, architecture_transition_v2 as transition
from . import controls_inventory as inventory, controls_inventory_checks as joins


class TransitionFixture(base.MetadataFixture):
    def closed_controls(self):
        cells=[dict(id=f'{ds}-{width}',dataset=ds,width=width,dimension=2)
               for ds in ('openalex','monet') for width in (1024,2048)]
        sources=[self.bind(controls.__file__)]
        forecast=self.write(self.root/'registrations/forecast.json',{'fixture':'measured'})
        roster=[dict(id=f'A-{i:03d}',phase='A',sources=sources,outputs=[],retained_gib_bound=0)
                for i in range(169)]
        reg=self.write(inventory.REG,dict(cells=cells,job_roster=roster,sources=sources,measured_forecast=forecast))
        core=self.write(self.root/'reviews/A-core.json',dict(status='passed',unresolved_material_objections=[],
                        registration=reg,measured_forecast=forecast))
        specs=[];receipts=[]
        for body in roster:
            spec=dict(body,registration=reg,admission_review=core,measured_forecast=forecast)
            binding=self.write(self.root/'specs'/(body['id']+'.json'),spec)
            copied=self.write(self.root/'jobs'/body['id']/'spec.json',spec)
            specs.append(binding)
            receipts.append(self.write(self.root/'jobs'/body['id']/'receipt.json',dict(
                id=body['id'],phase='A',status='complete',spec=copied,outputs=[],charged_cpu_seconds=1,gpu_stage_seconds=1)))
        manifest=self.write(inventory.MANIFEST,dict(specs=specs,registration=reg,core_review=core))
        queue=self.write(joins.QUEUE_REVIEW,dict(status='passed',unresolved_material_objections=[],registration=reg,
            measured_forecast=forecast,core_review=core,specification_manifest=manifest,permitted_specs=specs))
        self.write(joins.ADMISSION,dict(review=queue,registration=reg,specs=specs,status='admitted_complete_reviewed_roster'))
        fits=[];records={}
        for cell in cells:
            models={str(u):self.write(self.root/'phase-a'/cell['id']/f'model-{u}.json',{'fixture':u}) for u in (323102,650874)}
            resume=self.write(self.root/'phase-a'/cell['id']/'resume.json',{'fixture':'complete-state'})
            fit=self.write(self.root/'phase-a'/cell['id']/'fit.json',dict(cell=cell,actual_n=2000000,
                successful_updates=650874,scientific_horizon_status='complete',inference_reload_exact=True,
                inference_models=models,latest_resume_checkpoint=resume))
            fits.append(dict(cell=cell,fit=fit))
            records[cell['id']]=dict(status='complete',actual_n=2000000,successful_updates=650874,
                                     fit=fit,inference_models=models,resume=resume)
        barrier=dict(outstanding_A=[],live_A=[],execution='External one-core metadata audit; no live-job exclusion')
        audited=self.write(self.root/'reports/inventory.json',dict(status='passed',errors=[],live_a_count=0,
            auditor=self.bind(inventory.__file__),identity_checks=self.bind(joins.__file__),registration=reg,
            specification_manifest=manifest,receipts=receipts,completion_barrier=barrier,final_work_barrier=barrier,
            fits=fits,binding_checks=[]))
        completion=self.write(self.root/'reports/completion.json',dict(status='complete',inventory=audited,
            all_four_cells_and_required_analyses_complete=True,cells=records,accounting_manifest=receipts,
            resource_closure={'charged':controls.spending('A')}))
        reviewed=self.write(self.root/'reviews/completion.json',dict(status='passed',unresolved_material_objections=[],
                                completion=completion,inventory=audited))
        self.state.update(phase='A',phase_a_complete=False,phase_b_numerical_authorized=False)
        self.write(self.root/'state.json',self.state)
        self.a_review=reviewed;self.a_completion=completion;self.a_inventory=audited;self.a_receipts=receipts
        return reviewed

    def edit_completion(self,edit):
        value=common.read(self.a_completion['path']);edit(value)
        self.a_completion=self.write(self.a_completion['path'],value)
        review=common.read(self.a_review['path']);review['completion']=self.a_completion
        self.a_review=self.write(self.a_review['path'],review)

    def service(self,overrides=None):
        unit=transition.UNIT;unit.write_text('[Service]\n# Synthetic inactive fixture only\n')
        dropin=self.temp/'limits.conf';dropin.write_text('[Service]\n# Synthetic reviewed override\n')
        values=dict(ExecStart='{ path='+common.PYTHON+' ; argv[]='+common.PYTHON+' -B -m '+common.MODULE+
                    '.operations_b_v2 controller ; ignore_errors=no ; start_time=n/a ; }',
            FragmentPath=str(unit),DropInPaths=str(dropin),NeedDaemonReload='no',WorkingDirectory=str(transition.REPO),
            Environment=' '.join(k+'=1' for k in [*op.THREAD_KEYS,'PYTHONDONTWRITEBYTECODE']),
            KillMode='control-group',MemoryMax=str(32*common.GIB),CPUQuotaPerSecUSec='4s',Restart='on-failure',ExecCondition='')
        values.update(overrides or {})
        text='\n'.join(k+'='+v for k,v in values.items())+'\n'
        self.stack.enter_context(mock.patch.object(transition.subprocess,'check_output',return_value=text))
        return transition.effective_service_configuration()

    def transition_bundle(self):
        # No B admission is created. The generic bundle only supplies a fake
        # policy/review shape; all169 A receipts are independently constructed.
        self.bundle();self.closed_controls()
        authority_path=self.root/'registrations/authority.json'
        authority=common.read(authority_path)
        authority.update(required_initial_families=transition.FAMILIES,
                         mandatory_investigations=['learned2_32','density_pair'])
        ab=self.write(authority_path,authority)
        ar=self.write(self.root/'reviews/authority.json',dict(status='passed',unresolved_material_objections=[],resource_authority=ab))
        config=self.service()
        tests=self.write(self.root/'reports/fault-tests.json',dict(status='passed',failures=[],
                source_bindings=[self.bind(m.__file__) for m in (op,resources,admission,transition,op.dispatch)]))
        controller=self.write(self.root/'reviews/controller.json',dict(status='passed',unresolved_material_objections=[],
            controller_source=self.bind(op.__file__),dispatch_source=self.bind(op.dispatch.__file__),resource_policy_source=self.bind(resources.__file__),
            admission_writer=self.bind(admission.__file__),fault_tests=tests))
        decision=self.write(self.root/'reports/decision.json',{'fixture':'architecture decision'})
        frozen=self.root/'phase-a/protected.bin';frozen.write_bytes(b'closed-controls')
        signature=transition.file_signature(frozen)
        baseline=self.write(self.root/'registrations/storage.json',dict(builder=self.bind(transition.__file__),
            controls_review=self.a_review,controls_completion=self.a_completion,
            phase_a_closed_owned_bytes=signature['allocated_bytes'],phase_a_files={str(frozen):signature},
            protected_phase_a_files={str(frozen):dict(signature=signature,sha256=common.sha(frozen))}))
        review=self.write(self.root/'reviews/transition.json',dict(status='passed',unresolved_material_objections=[],
            transition_source=self.bind(transition.__file__),controller_source=self.bind(op.__file__),dispatch_source=self.bind(op.dispatch.__file__),
            resource_policy_source=self.bind(resources.__file__),admission_writer=self.bind(admission.__file__),
            installed_service_unit=self.bind(transition.UNIT),effective_service_configuration=config,
            controller_review=controller,architecture_authority_review=ar,architecture_authority=ab,
            storage_baseline=baseline,controls_review=self.a_review,architecture_decision_record=decision))
        self.transition_review=review;self.frozen=frozen
        return Path(review['path'])

    def test_transition_requires_current_dispatch_source(self):
        review=self.transition_bundle();record=common.read(review)
        record['dispatch_source']=dict(record['dispatch_source'],sha256='0'*64);self.write(review,record)
        with self.assertRaises(AssertionError):transition._activate(review,charge_path=self.root/'accounting/synthetic.json')
        self.assertFalse(common.read(self.root/'state.json')['phase_b_numerical_authorized'])

    def test_controller_review_requires_current_dispatch_source(self):
        review=self.transition_bundle();record=common.read(review);controller=common.read(record['controller_review']['path'])
        controller['dispatch_source']=dict(controller['dispatch_source'],sha256='0'*64)
        record['controller_review']=self.write(record['controller_review']['path'],controller);self.write(review,record)
        with self.assertRaises(AssertionError):transition._activate(review,charge_path=self.root/'accounting/synthetic.json')
        self.assertFalse(common.read(self.root/'state.json')['phase_b_numerical_authorized'])

    def test_fault_receipt_must_include_dispatch_source(self):
        review=self.transition_bundle();record=common.read(review);controller=common.read(record['controller_review']['path'])
        tests=common.read(controller['fault_tests']['path']);tests['source_bindings'].remove(self.bind(op.dispatch.__file__))
        controller['fault_tests']=self.write(controller['fault_tests']['path'],tests)
        record['controller_review']=self.write(record['controller_review']['path'],controller);self.write(review,record)
        with self.assertRaises(AssertionError):transition._activate(review,charge_path=self.root/'accounting/synthetic.json')
        self.assertFalse(common.read(self.root/'state.json')['phase_b_numerical_authorized'])

    def test_complete_169_barrier_and_exact_cost_closure(self):
        review=self.closed_controls();completion,audit=transition.controls_barrier(review)
        self.assertEqual(len(audit['receipts']),169)
        self.assertEqual(completion['resource_closure']['charged'],dict(cpu_seconds=169,gpu_stage_seconds=169))

    def test_missing_or_failed_terminal_receipt(self):
        review=self.closed_controls();path=Path(self.a_receipts[50]['path']);old=path.read_bytes();path.unlink()
        with self.assertRaisesRegex(RuntimeError,'Missing completed receipt'):transition.controls_barrier(review)
        path.write_bytes(old);value=common.read(path);value['status']='failed';self.write(path,value)
        with self.assertRaisesRegex(RuntimeError,'Incomplete/wrong receipt'):transition.controls_barrier(review)

    def test_169_count_does_not_hide_duplicate_spec(self):
        review=self.closed_controls();manifest=common.read(inventory.MANIFEST)
        manifest['specs'][-1]=manifest['specs'][0];self.write(inventory.MANIFEST,manifest)
        # Test the actual barrier directly because the outer inventory also
        # correctly rejects the changed manifest digest before this join.
        with self.assertRaisesRegex(RuntimeError,'roster mismatch/duplicate'):
            joins.barrier(inventory.Audit(),common.read(inventory.REG),manifest)

    def test_changed_executed_spec_is_rejected(self):
        review=self.closed_controls();receipt=common.read(self.a_receipts[0]['path'])
        Path(receipt['spec']['path']).write_text('{}\n')
        with self.assertRaisesRegex(RuntimeError,'artifact missing/changed'):transition.controls_barrier(review)

    def test_checkpoint_only_or_wrong_population_cannot_close(self):
        self.closed_controls()
        self.edit_completion(lambda v:v['cells']['openalex-1024'].update(successful_updates=323102))
        with self.assertRaises(AssertionError):transition.controls_barrier(self.a_review)
        self.edit_completion(lambda v:v['cells']['openalex-1024'].update(successful_updates=650874,actual_n=1000000))
        with self.assertRaises(AssertionError):transition.controls_barrier(self.a_review)

    def test_new_a_cost_after_review_is_rejected(self):
        review=self.closed_controls()
        self.write(self.root/'accounting/late-A.json',dict(phase='A',cpu_seconds=1,gpu_stage_seconds=0))
        with self.assertRaisesRegex(AssertionError,'A costs changed'):transition.controls_barrier(review)

    def test_actual_fit_horizon_population_reload_and_exports_are_joined(self):
        self.closed_controls();original_inventory=common.read(self.a_inventory['path'])
        original_completion=common.read(self.a_completion['path'])
        original_review=common.read(self.a_review['path'])
        fit_binding=original_inventory['fits'][0]['fit'];original_fit=common.read(fit_binding['path'])
        for change in [dict(actual_n=1000000),dict(successful_updates=323102),dict(inference_reload_exact=False),
                       dict(scientific_horizon_status='checkpoint_only'),dict(inference_models={'323102':original_fit['inference_models']['323102']}),
                       dict(latest_resume_checkpoint=original_fit['inference_models']['650874'])]:
            fit=dict(original_fit,**change);fb=self.write(fit_binding['path'],fit)
            inv=json.loads(json.dumps(original_inventory));inv['fits'][0]['fit']=fb
            ib=self.write(self.a_inventory['path'],inv)
            completion=json.loads(json.dumps(original_completion));completion['inventory']=ib
            completion['cells'][fit['cell']['id']]['fit']=fb
            cb=self.write(self.a_completion['path'],completion)
            reviewed=dict(original_review,inventory=ib,completion=cb);rb=self.write(self.a_review['path'],reviewed)
            with self.subTest(change=change):
                with self.assertRaises(AssertionError):transition.controls_barrier(rb)

    def test_live_worker_blocks_the_actual_barrier(self):
        review=self.closed_controls()
        self.write(self.root/'jobs/A-000/state.json',dict(id='A-000',phase='A',status='complete'))
        with mock.patch.object(controls,'owned_group_alive',return_value=True):
            with self.assertRaisesRegex(RuntimeError,'Live A workers'):transition.controls_barrier(review)

    def test_effective_service_loaded_dropins_and_exact_command(self):
        config=self.service()
        self.assertEqual(config['ExecStart'],[common.PYTHON,'-B','-m',common.MODULE+'.operations_b_v2','controller'])
        self.assertEqual(len(config['drop_in_bindings']),1)

    def test_stale_service_reload_wrong_threads_and_wrong_limits_rejected(self):
        for changed in ({'NeedDaemonReload':'yes'},{'Environment':'OMP_NUM_THREADS=8'},
                        {'MemoryMax':str(33*common.GIB)},{'CPUQuotaPerSecUSec':'8s'},
                        {'ExecStart':'{ argv[]=/usr/bin/python3 -m fake controller ; ignore_errors=no ; }'}):
            with self.subTest(changed=changed):
                with self.assertRaises(AssertionError):self.service(changed)

    def test_active_brief_or_controller_prevents_transition(self):
        for active_unit in transition.UNITS:
            def status(argv,**kw):
                return type('Result',(),{'stdout':('active' if argv[-1]==active_unit else 'inactive')+'\n','returncode':0})()
            with self.subTest(unit=active_unit),mock.patch.object(transition.subprocess,'run',side_effect=status):
                with self.assertRaisesRegex(AssertionError,'Stop controller and heartbeat'):
                    with transition.quiescent():self.fail('Must not enter transition')

    def test_b_queue_or_outstanding_a_queue_prevents_transition(self):
        for phase in ('B','A'):
            binding=self.write(self.root/'specs/pending.json',dict(id='pending',phase=phase))
            self.write(self.root/'queue/cpu/pending.json',dict(spec=binding))
            with self.subTest(phase=phase):
                with self.assertRaisesRegex(AssertionError,'B queue|Outstanding A'):
                    with transition.quiescent():self.fail('Must not enter transition')

    def test_activation_receipt_precedes_state_and_exact_replay(self):
        review=self.transition_bundle();original=transition.write;observations=[]
        def write(path,value):
            if Path(path)==self.root/'state.json' and value.get('phase_b_numerical_authorized'):
                observations.append((self.root/'transitions/phase-b-v1.json').exists())
            return original(path,value)
        with mock.patch.object(transition,'write',side_effect=write):
            receipt=transition._activate(review,charge_path=self.root/'accounting/B-test.json')
            first=receipt.read_bytes()
            self.assertEqual(transition._activate(review,charge_path=self.root/'accounting/B-test.json'),receipt)
            self.assertEqual(first,receipt.read_bytes())
        self.assertEqual(observations,[True,True])
        self.assertTrue(common.read(self.root/'state.json')['phase_b_numerical_authorized'])

    def test_receipt_survives_failed_state_write_and_exact_replay_completes(self):
        review=self.transition_bundle();original=transition.write
        def fail_state(path,value):
            if Path(path)==self.root/'state.json' and value.get('phase_b_numerical_authorized'):
                raise OSError('Injected state-write interruption after receipt')
            return original(path,value)
        with mock.patch.object(transition,'write',side_effect=fail_state):
            with self.assertRaisesRegex(OSError,'state-write interruption'):
                transition._activate(review,charge_path=self.root/'accounting/B-test.json')
        receipt=self.root/'transitions/phase-b-v1.json';committed=receipt.read_bytes()
        self.assertFalse(common.read(self.root/'state.json')['phase_b_numerical_authorized'])
        transition._activate(review,charge_path=self.root/'accounting/B-test.json')
        self.assertEqual(committed,receipt.read_bytes())
        self.assertTrue(common.read(self.root/'state.json')['phase_b_numerical_authorized'])

    def test_changed_a_bytes_prevent_activation(self):
        review=self.transition_bundle();self.frozen.write_bytes(b'changed-controls')
        with self.assertRaisesRegex(AssertionError,'A evidence changed'):transition._activate(review,charge_path=self.root/'accounting/B-test.json')
        self.assertFalse(common.read(self.root/'state.json')['phase_b_numerical_authorized'])

    def test_activation_low_space_reserves_metadata_growth(self):
        review=self.transition_bundle()
        with mock.patch.object(transition.shutil,'disk_usage',return_value=type('Disk',(),{'free':60*common.GIB})()):
            with self.assertRaises(AssertionError):transition._activate(review,charge_path=self.root/'accounting/B-test.json')
        self.assertFalse((self.root/'transitions/phase-b-v1.json').exists())

    def test_changed_loaded_service_prevents_activation(self):
        review=self.transition_bundle()
        with mock.patch.object(transition,'effective_service_configuration',return_value={'unreviewed':'change'}):
            with self.assertRaises(AssertionError):transition._activate(review,charge_path=self.root/'accounting/B-test.json')

    def test_missing_family_or_dimension_investigation_is_rejected(self):
        review=self.transition_bundle();record=common.read(review)
        original=common.read(record['architecture_authority']['path'])
        for key,value in [('required_initial_families',transition.FAMILIES[:-1]),('mandatory_investigations',['density_pair'])]:
            authority=dict(original);authority[key]=value
            ab=self.write(record['architecture_authority']['path'],authority)
            ar=self.write(record['architecture_authority_review']['path'],dict(status='passed',unresolved_material_objections=[],resource_authority=ab))
            updated=dict(record,architecture_authority=ab,architecture_authority_review=ar);self.write(review,updated)
            with self.subTest(key=key):
                with self.assertRaises(AssertionError):transition._activate(review,charge_path=self.root/'accounting/B-test.json')

    def test_fault_report_must_bind_transition_source(self):
        review=self.transition_bundle();record=common.read(review)
        controller=common.read(record['controller_review']['path']);tests=common.read(controller['fault_tests']['path'])
        tests['source_bindings'].remove(self.bind(transition.__file__))
        controller['fault_tests']=self.write(controller['fault_tests']['path'],tests)
        record['controller_review']=self.write(record['controller_review']['path'],controller);self.write(review,record)
        with self.assertRaises(AssertionError):transition._activate(review,charge_path=self.root/'accounting/B-test.json')

    def test_activation_replay_cannot_substitute_review(self):
        review=self.transition_bundle();transition._activate(review,charge_path=self.root/'accounting/B-test.json')
        record=common.read(review);record['unrelated_note']='different reviewed identity';self.write(review,record)
        with self.assertRaises(AssertionError):transition._activate(review,charge_path=self.root/'accounting/B-test.json')

    def prepare_inputs(self):
        self.closed_controls()
        prep=self.root/'registrations/preparation.json';self.write(prep,self.prep())
        charge=self.root/'accounting/B-preparation.json';self.write(charge,dict(phase='B',cpu_seconds=965,gpu_stage_seconds=0))
        destination=self.root/'registrations/prepared-baseline.json'
        return Path(self.a_review['path']),prep,destination,charge

    def test_actual_prepare_publishes_protected_baseline_without_activation(self):
        review,prep,destination,charge=self.prepare_inputs()
        transition._prepare(review,prep,destination,charge_path=charge)
        saved=common.read(destination)
        self.assertEqual(saved['controls_review'],self.a_review)
        self.assertIn(self.a_completion['path'],saved['protected_phase_a_files'])
        self.assertIn(str(inventory.REG),saved['protected_phase_a_files'])
        self.assertNotIn(str(prep),saved['phase_a_files'])
        self.assertFalse(common.read(self.root/'state.json')['phase_b_numerical_authorized'])

    def test_actual_prepare_rejects_alias_and_mandatory_a_relabel(self):
        review,prep,destination,charge=self.prepare_inputs()
        alias=prep.parent/'..'/'registrations'/prep.name
        with self.assertRaises(AssertionError):transition._prepare(review,alias,destination,charge_path=charge)
        preparation=common.read(prep);preparation['phase_b_files'].append(self.a_completion);self.write(prep,preparation)
        with self.assertRaisesRegex(AssertionError,'mandatory A'):
            transition._prepare(review,prep,destination,charge_path=charge)
        self.assertFalse(destination.exists())

    def test_bounded_reserves_before_action_and_settles_timeout(self):
        calls=[];observed=[]
        def action(*args,charge_path):
            observed.append(common.read(charge_path))
            raise TimeoutError('Injected transition action timeout')
        with (mock.patch.object(transition,'_prepare',side_effect=action),
              mock.patch.object(transition.os,'sched_setaffinity',return_value=None),
              mock.patch.object(transition.signal,'signal',return_value=None),
              mock.patch.object(transition.signal,'alarm',side_effect=calls.append)):
            with self.assertRaisesRegex(TimeoutError,'action timeout'):transition.bounded('prepare','unused')
        self.assertEqual(calls,[900,60,0]);self.assertEqual(len(observed),1)
        self.assertEqual(observed[0]['cpu_seconds'],965)
        charge=common.read(next((self.root/'accounting').glob('B-transition-*.json')))
        self.assertEqual(charge['status'],'settled_with_bounded_finalization_allowance')
        self.assertGreaterEqual(charge['cpu_seconds'],65);self.assertLess(charge['cpu_seconds'],965)

    def test_bounded_lock_open_failure_still_settles_cost(self):
        original=Path.open;calls=[]
        def fail_guard(path,*args,**kwargs):
            if path==self.root/'.metadata-budget.lock':raise OSError('Injected metadata-lock open failure')
            return original(path,*args,**kwargs)
        with (mock.patch.object(Path,'open',fail_guard),
              mock.patch.object(transition.os,'sched_setaffinity',return_value=None),
              mock.patch.object(transition.signal,'signal',return_value=None),
              mock.patch.object(transition.signal,'alarm',side_effect=calls.append),
              mock.patch.object(transition,'_prepare',side_effect=AssertionError('Must not execute action'))):
            with self.assertRaisesRegex(OSError,'metadata-lock open failure'):transition.bounded('prepare','unused')
        self.assertEqual(calls,[900,60,0])
        charge=common.read(next((self.root/'accounting').glob('B-transition-*.json')))
        self.assertEqual(charge['status'],'settled_with_bounded_finalization_allowance')
        self.assertGreaterEqual(charge['cpu_seconds'],65)


def main(destination):
    assert sys.dont_write_bytecode
    assert Path(destination).is_absolute() and Path(destination).is_relative_to(common.ROOT/'reports')
    # Run only transition-specific tests; the base23 have their own receipt.
    suite=unittest.TestSuite(TransitionFixture(name) for name in sorted(TransitionFixture.__dict__) if name.startswith('test_'))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    output=dict(status='passed' if result.wasSuccessful() else 'failed',tests_run=result.testsRun,
        failures=[{'test':str(test),'traceback':trace} for test,trace in [*result.failures,*result.errors]],
        source_bindings=base.SOURCE_BINDINGS+[common.bind(base.__file__),common.bind(__file__)],completed_utc=common.now(),
        scope='Synthetic169-receipt controls barrier, inactive-service and transition fixtures. No real campaign closure, service changes or numerical work.')
    durable_common.immutable(destination,output)
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':
    raise SystemExit(main(sys.argv[1]))
