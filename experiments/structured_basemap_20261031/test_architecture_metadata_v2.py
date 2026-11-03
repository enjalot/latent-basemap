"""Isolated stdlib fault fixtures. No model, array, GPU or live queue access.

Run only under the separately registered metadata preparation bound, with -B.
All runtime roots, source identities and external process interfaces are replaced
before a function under test is called. These are not numerical qualifications.
"""
from contextlib import ExitStack
from pathlib import Path
from datetime import datetime, timedelta, timezone
from unittest import mock
import json
import os
import shutil
import sys
import tempfile
import unittest

from . import common, durable_common, operations_v2 as controls
from . import operations_b_v2 as op, architecture_resources as res
from . import architecture_admit_v2 as admit, architecture_transition_v2 as transition
from . import controls_inventory as inventory, controls_inventory_checks as joins
from experiments.universality_capacity_20261029 import scheduler_v3 as scheduler


MODULES = [common,durable_common,controls,op,res,admit,transition,inventory,joins,scheduler,op.dispatch]
SOURCE_BINDINGS = [common.bind(m.__file__) for m in MODULES]
ORIGINAL_RUN = op.run


class MetadataFixture(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        temporary_root=Path(os.environ['STRUCTURED_FIXTURE_TMPDIR'])
        assert temporary_root.is_absolute() and temporary_root==temporary_root.resolve()
        self.temp=Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix='fixture-',dir=temporary_root)))
        self.root=self.temp/'root';self.docs=self.temp/'docs';self.runtime=self.temp/'runtime';self.labs=self.temp/'labs'
        for p in (self.root,self.docs,self.runtime,self.labs):p.mkdir()
        for name in ('registrations','reviews','specs','queue/cpu','queue/gpu','jobs','accounting','admissions','code','phase-a','phase-b'):
            (self.root/name).mkdir(parents=True,exist_ok=True)
        for module in MODULES:
            copied=self.runtime/(module.__name__.replace('.','_')+'.py')
            shutil.copyfile(module.__file__,copied)
            for key,value in [('ROOT',self.root),('DOCS',self.docs),('RUNTIME',self.runtime),('LABS',self.labs),
                              ('REPO',self.temp/'repo'),('COORD',self.labs/'coord.json'),('__file__',str(copied))]:
                self.stack.enter_context(mock.patch.object(module,key,value,create=True))
        for module in (controls,op):
            for name in ('acquire_gpu','controller','run','coordinate','gpu_snapshot','stop_group','group_members'):
                self.stack.enter_context(mock.patch.object(module,name,side_effect=AssertionError('Forbidden external interface: '+name)))
            self.stack.enter_context(mock.patch.object(module,'alive',return_value=False))
            self.stack.enter_context(mock.patch.object(module,'owned_group_alive',return_value=False))
        for module in (inventory,joins):
            self.stack.enter_context(mock.patch.object(module,'REG',self.root/'registrations/A.json'))
            self.stack.enter_context(mock.patch.object(module,'MANIFEST',self.root/'registrations/A-manifest.json'))
        self.stack.enter_context(mock.patch.object(joins,'QUEUE_REVIEW',self.root/'reviews/A-queue.json'))
        self.stack.enter_context(mock.patch.object(joins,'ADMISSION',self.root/'admissions/A.json'))
        self.stack.enter_context(mock.patch.object(transition,'UNIT',self.temp/'unit.service'))
        self.stack.enter_context(mock.patch.object(transition.subprocess,'run',return_value=type('Result',(),{'stdout':'inactive\n','returncode':3})()))
        self.stack.enter_context(mock.patch.object(transition.subprocess,'check_output',side_effect=AssertionError('Unstubbed external command')))
        self.stack.enter_context(mock.patch.object(transition.subprocess,'Popen',side_effect=AssertionError('Forbidden process launch')))
        for name in ('kill','killpg'):
            self.stack.enter_context(mock.patch.object(os,name,side_effect=AssertionError('Forbidden process signal')))
        self.stack.enter_context(mock.patch.object(op.shutil,'disk_usage',return_value=type('Disk',(),{'free':200*common.GIB})()))
        self.write(self.docs/'architecture-preparation.md',{'fixture':True})
        self.write(self.root/'baseline.json',dict(phase_a_files={},protected_phase_a_files={},phase_a_closed_owned_bytes=0))
        done=self.write(self.root/'reviews/A-completion.json',{'status':'complete'})
        reviewed=self.write(self.root/'reviews/A-review.json',dict(status='passed',unresolved_material_objections=[],completion=done))
        self.state=dict(phase='B_preparation',phase_a_complete=True,phase_b_numerical_authorized=True,
                        controls_completion=done,controls_review=reviewed,phase_b_storage_baseline=self.bind(self.root/'baseline.json'),admitted_tasks=[])
        self.write(self.root/'state.json',self.state)

    def write(self,path,value):
        durable_common.write(path,value)
        return self.bind(path)

    def bind(self,path):
        return common.bind(path)

    def bundle(self,count=2,memory_gib=1):
        card_reg=self.write(self.root/'registrations/card.json',{'fixture':'complete-scientific-card'})
        ledger=self.write(self.root/'registrations/ledger.json',{'budgets':{'B':dict(gpu_stage_hours=48,cpu_core_hours=240,
                    retained_gib=4,physical_gib=6,protected_closeout_cpu_core_hours=8,
                    gpu_buckets=dict(breadth=19,depth=18,shared=6,reserve=5))}})
        now=datetime.now(timezone.utc)
        limits=dict(registration=card_reg,family_id='P1',bucket_id='breadth',gpu_seconds_cap=7200,cpu_seconds_cap=57600,
                    host_gib_cap=8,full_device_gib_cap=4,retained_gib_cap=1,physical_gib_cap=2,wall_seconds_cap=96*3600,
                    numerical_stop_utc=(now+timedelta(hours=12)).isoformat(),report_stop_utc=(now+timedelta(hours=14)).isoformat(),
                    gpu_stage_classifications={'fit':{'diagnostic_question_id':None,'diagnostic_id':None}},stage_gpu_seconds_caps={'fit':7200})
        policy=dict(phase='B',status='registered',ledger=ledger,cards={'P1-R1':limits},non_task_retained_gib_cap=.125,
                    gpu_buckets_seconds={k:v*3600 for k,v in dict(breadth=19,depth=18,shared=6,reserve=5).items()},
                    family_caps={'P1':{'retained_gib_cap':1}},diagnostic_rules={})
        authority=self.write(self.root/'registrations/authority.json',policy)
        ar=self.write(self.root/'reviews/authority.json',dict(status='passed',unresolved_material_objections=[],resource_authority=authority))
        self.state.update(architecture_authority=authority,architecture_authority_review=ar)
        self.write(self.root/'state.json',self.state)
        sources=[self.bind(m.__file__) for m in (op,res,admit,transition,op.dispatch)]
        bodies=[]
        for i in range(count):
            ident='B-fixture-'+str(i)
            folder=self.root/'phase-b/probe'/str(i)
            bodies.append(dict(id=ident,phase='B',kind='qualification',card_id='P1-R1',family_id='P1',bucket_id='breadth',stage_id='fit',
                card_registration=card_reg,resource_authority=authority,admission_id='B-fixture',tranche_id='B-fixture-probe',
                gpu=False,workers=1,library_threads=1,seconds=10,memory_gib=memory_gib,device_gib=0,new_disk_gib=.01,
                retained_gib_bound=.005,cpu_seconds_bound=60,gpu_seconds_bound=0,
                deadline_utc=limits['numerical_stop_utc'],argv=[op.PYTHON,'-c','pass'],sources=sources,
                disk_paths=[str(folder)],outputs=[str(folder/'result.json')],dependencies=[]))
        retained=[str(self.root/'jobs'/b['id']) for b in bodies]+[str(self.root/'code'/b['sha256']) for b in sources]
        tranche=dict(id='B-fixture-probe',phase='B',card_id='P1-R1',ordinal=1,gpu_seconds_cap=360,cpu_seconds_cap=3600,
                     wall_seconds_cap=1800,workers_cap=2,host_gib_cap=8,scratch_gib_cap=1,retained_receipts_mib_cap=64,
                     owned_scratch_directories=[str(self.root/'phase-b/probe')],owned_retained_paths=retained)
        scientific=self.write(self.root/'registrations/science.json',{'fixture':'full-comparison'})
        scorers=self.write(self.root/'registrations/scorers.json',{'fixture':'full-scorer-roster'})
        lifetime=self.write(self.root/'registrations/lifetimes.json',{'fixture':'nonoverlapping-lifetimes'})
        registration=dict(phase='B',status='registered',admission_id='B-fixture',card_registration=card_reg,sources=sources,job_roster=bodies,
                    qualification_tranche=tranche,scientific_roster=scientific,scorer_roster=scorers,
                    storage_forecast=dict(additional_peak_gib=.1,lifetime_inventory=lifetime))
        rb=self.write(self.root/'registrations/execution.json',registration)
        core=self.write(self.root/'reviews/core.json',dict(status='passed',unresolved_material_objections=[],registration=rb,
                    card_registration=card_reg,controller_source=self.bind(op.__file__),scientific_roster=scientific,scorer_roster=scorers))
        specs=[dict(b,registration=rb,admission_review=core) for b in bodies]
        review=self.write(self.root/'reviews/execution.json',dict(status='passed',unresolved_material_objections=[],registration=rb,
                    card_registration=card_reg,controller_source=self.bind(op.__file__),resource_policy_source=self.bind(res.__file__),
                    admission_writer=self.bind(admit.__file__),core_review=core,permitted_spec_bodies=specs))
        specs=[dict(s,execution_review=review) for s in specs]
        manifest=self.write(self.root/'specs/manifest.json',dict(phase='B',registration=rb,
                    specs=[self.write(self.root/'specs'/(s['id']+'.json'),s) for s in specs]))
        self.specs=specs;self.registration=registration
        self.review=Path(review['path']);self.manifest=Path(manifest['path'])
        return specs

    def terminal(self,spec,content=None,status='complete'):
        output=Path(spec['outputs'][0]);self.write(output,content or {'status':'complete'})
        spec_binding=self.write(self.root/'jobs'/spec['id']/'spec.json',spec)
        return self.write(self.root/'jobs'/spec['id']/'receipt.json',dict(id=spec['id'],phase='B',status=status,spec=spec_binding,
                    gpu_stage_seconds=0,charged_cpu_seconds=7,outputs=[self.bind(output)]))

    def test_partial_queue_is_committed_and_replay_preserves_clock(self):
        specs=self.bundle()
        original=admit.immutable
        def fail_queue(path,value):
            if Path(path)==self.root/'queue/cpu'/(specs[1]['id']+'.json'):
                raise OSError('Injected queue-write interruption')
            return original(path,value)
        with mock.patch.object(admit,'immutable',side_effect=fail_queue),self.assertRaises(OSError):
            admit._enqueue(self.review,self.manifest)
        self.assertEqual(len(res.committed_specs()),2)
        self.assertEqual(res.spending()['cpu_seconds'],120)
        clock=self.bind(self.root/'card-clocks/P1-R1.json')
        admit._enqueue(self.review,self.manifest)
        self.assertEqual(len(list((self.root/'queue/cpu').glob('*.json'))),2)
        self.assertEqual(clock,self.bind(self.root/'card-clocks/P1-R1.json'))
        admit._enqueue(self.review,self.manifest)
        self.assertEqual(res.spending()['cpu_seconds'],120)

    def test_terminal_cost_replaces_only_its_reservation(self):
        specs=self.bundle();admit._enqueue(self.review,self.manifest)
        self.terminal(specs[0])
        self.assertEqual(res.spending()['cpu_seconds'],67)
        self.assertAlmostEqual(res.retained_commitment(),.135)

    def test_terminal_spec_mismatch_is_not_accepted(self):
        specs=self.bundle();admit._enqueue(self.review,self.manifest)
        self.terminal(dict(specs[0],memory_gib=2))
        with self.assertRaisesRegex(AssertionError,'Terminal receipt differs'):
            res.spending()

    def test_consumer_requires_successful_producer_and_exact_bytes(self):
        s=self.bundle()[0];admit._enqueue(self.review,self.manifest)
        dep={'producer_task_id':s['id'],'path':s['outputs'][0],'status':'complete'}
        self.write(Path(dep['path']),{'status':'complete'})
        with self.assertRaises(FileNotFoundError):res.producer_dependency(dep)
        self.terminal(s,status='failed')
        with self.assertRaisesRegex(AssertionError,'complete terminal receipt'):res.producer_dependency(dep)
        self.terminal(s);res.producer_dependency(dep)
        self.write(Path(dep['path']),{'status':'complete','changed':True})
        with self.assertRaisesRegex(AssertionError,'Changed binding'):res.producer_dependency(dep)

    def test_missing_or_incorrect_gpu_classification_fails(self):
        specs=self.bundle()
        for changes in ({'stage_id':None},{'stage_id':'unknown'},{'diagnostic_question_id':'unregistered','diagnostic_id':'D1'}):
            candidate=dict(specs[0],gpu=True,gpu_seconds_bound=30,**changes)
            with self.assertRaises(AssertionError):res.validate(candidate,allow_unadmitted_clock=True)

    def test_negative_retention_and_wrong_family_fail(self):
        specs=self.bundle()
        for changes in ({'retained_gib_bound':-.1},{'family_id':'M4'}):
            with self.assertRaises(AssertionError):res.validate(dict(specs[0],**changes),allow_unadmitted_clock=True)

    def test_complete_roster_preserves_protected_cpu(self):
        specs=self.bundle()
        self.write(self.root/'accounting/prior.json',dict(phase='B',cpu_seconds=231.5*3600,gpu_stage_seconds=0))
        candidates=[dict(s,cpu_seconds_bound=1800) for s in specs]
        with mock.patch.object(res,'review_allowlist'),self.assertRaisesRegex(AssertionError,'CPU budget incl outstanding'):
            op.validate(candidates[0],check_dependencies=False,allow_unadmitted_clock=True,extra_specs=candidates)

    def test_first_probe_retention_cannot_bypass_64mib(self):
        s=self.bundle()[0]
        with mock.patch.object(res,'review_allowlist'),self.assertRaisesRegex(AssertionError,'tranche retained'):
            op.validate(dict(s,retained_gib_bound=65/1024),check_dependencies=False,allow_unadmitted_clock=True)

    def test_non_task_metadata_cap_accepts_boundary_and_rejects_excess(self):
        s=self.bundle()[0]
        with mock.patch.object(op,'owned_usage',return_value=128*1024**2):
            op.validate(s,check_dependencies=False,allow_unadmitted_clock=True)
        with mock.patch.object(op,'owned_usage',return_value=128*1024**2+4096),self.assertRaisesRegex(AssertionError,'Non-task preparation'):
            op.validate(s,check_dependencies=False,allow_unadmitted_clock=True)

    def test_global_task_retention_leaves_128mib_metadata_room(self):
        s=self.bundle()[0]
        policy_path=Path(self.state['architecture_authority']['path']);policy=common.read(policy_path)
        # Isolate the aggregate gate with a synthetic4GiB card; real narrower
        # card/family caps are independently checked in their own fixtures.
        policy['cards']['P1-R1']['retained_gib_cap']=4
        policy['family_caps']['P1']['retained_gib_cap']=4
        authority=self.write(policy_path,policy)
        self.state['architecture_authority']=authority
        self.state['architecture_authority_review']=self.write(self.root/'reviews/authority.json',dict(status='passed',unresolved_material_objections=[],resource_authority=authority))
        self.write(self.root/'state.json',self.state)
        candidate=dict(s,kind='production',resource_authority=authority,retained_gib_bound=3.875,
                       measured_forecast=self.write(self.root/'registrations/cost.json',{'fixture':'budget-only'}))
        with mock.patch.object(res,'review_allowlist'):
            op.validate(candidate,check_dependencies=False,allow_unadmitted_clock=True)
            with self.assertRaisesRegex(AssertionError,'Per-phase retained commitments'):
                op.validate(dict(candidate,retained_gib_bound=3.875+1/1024),check_dependencies=False,allow_unadmitted_clock=True)

    def test_concurrent_card_host_reservations_are_aggregated(self):
        specs=self.bundle(memory_gib=5);admit._enqueue(self.review,self.manifest)
        self.write(self.root/'jobs'/specs[0]['id']/'state.json',dict(status='running',spec=specs[0],controller={'fixture':True},
                   disk_paths=specs[0]['disk_paths'],cpu_affinity=[0],phase='B'))
        with mock.patch.object(op,'alive',return_value=True),self.assertRaisesRegex(AssertionError,'Aggregate card host reservations'):
            ORIGINAL_RUN(self.root/'specs'/(specs[1]['id']+'.json'))

    def test_scope_cannot_alias_phase_a(self):
        s=self.bundle()[0]
        for path in (self.root/'phase-a/o',self.root/'phase-b/../phase-a/o'):
            with self.assertRaises(AssertionError):
                op.validate(dict(s,disk_paths=[str(path)],outputs=[str(path/'result.json')]),allow_unadmitted_clock=True)

    def test_future_dependency_cycle_is_rejected(self):
        specs=self.bundle()
        candidates=[dict(specs[0],dependencies=[dict(producer_task_id=specs[1]['id'],path=specs[1]['outputs'][0])]),
                    dict(specs[1],dependencies=[dict(producer_task_id=specs[0]['id'],path=specs[0]['outputs'][0])])]
        with self.assertRaisesRegex(AssertionError,'Cyclic'):admit.validate_dependencies(candidates)

    def test_snapshot_paths_enter_card_ownership(self):
        s=self.bundle()[0]
        paths=res.card_paths(s['card_id'],[s])
        self.assertTrue(all(str(self.root/'code'/b['sha256']) in paths for b in s['sources']))

    def test_altered_admission_clock_blocks_replay(self):
        self.bundle();admit._enqueue(self.review,self.manifest)
        path=self.root/'card-clocks/P1-R1.json';value=common.read(path)
        value['first_admitted_numerical_utc']=(datetime.now(timezone.utc)-timedelta(minutes=1)).isoformat();self.write(path,value)
        with self.assertRaises(AssertionError):admit._enqueue(self.review,self.manifest)
        self.assertEqual(len(res.committed_specs()),2)

    def test_source_change_invalidates_admission(self):
        self.bundle();Path(op.__file__).write_text('tampered fixture source')
        with self.assertRaises(AssertionError):admit._enqueue(self.review,self.manifest)
        self.assertFalse((self.root/'admissions/B-fixture.json').exists())

    def test_pending_storage_credits_materialized_bytes(self):
        specs=self.bundle();admit._enqueue(self.review,self.manifest)
        old=common.read(self.root/'admissions/B-fixture.json')
        fresh=dict(specs[0],id='B-next',disk_paths=[str(self.root/'phase-b/next')],outputs=[str(self.root/'phase-b/next/out.json')])
        before=admit.validate_storage(self.registration,[fresh],'B-next')
        material=Path(specs[0]['disk_paths'][0])/'materialized.bin';material.parent.mkdir(parents=True,exist_ok=True)
        material.write_bytes(b'x'*16384)
        after=admit.validate_storage(self.registration,[fresh],'B-next')
        self.assertLess(after['other_unmaterialized_bytes'],before['other_unmaterialized_bytes'])
        self.assertEqual(after['same_card_unmaterialized_bytes'],after['other_unmaterialized_bytes'])
        material.unlink()
        restored=admit.validate_storage(self.registration,[fresh],'B-next')
        self.assertEqual(restored['other_unmaterialized_bytes'],before['other_unmaterialized_bytes'])
        self.assertEqual(common.read(self.root/'admissions/B-fixture.json'),old)

    def test_overlapping_unfinished_admission_is_rejected(self):
        specs=self.bundle();admit._enqueue(self.review,self.manifest)
        with self.assertRaisesRegex(AssertionError,'overlapping numerical'):
            admit.validate_storage(self.registration,[dict(specs[0],id='B-next')],'B-next')

    def prep(self,extra=()):
        required=[Path(m.__file__) for m in (op,res,admit,transition,op.dispatch)]+[self.docs/'architecture-preparation.md']
        required+=list((self.root/'reviews').glob('architecture*.json'))
        return dict(phase='B',status='registered_preparation_ownership',phase_b_files=[self.bind(p) for p in [*required,*extra]],mutable_shared_files=[])

    def snapshot(self,prep=None,mandatory=()):
        preparation=prep or self.prep()
        path=self.root/'registrations/preparation.json';self.write(path,preparation)
        charge=self.root/'accounting/B-prepare.json';self.write(charge,dict(phase='B',cpu_seconds=965,gpu_stage_seconds=0))
        # The real baseline destination does not exist before snapshot.
        # Remove the fixture's initial placeholder to preserve that boundary.
        (self.root/'baseline.json').unlink(missing_ok=True)
        return transition.snapshot(preparation,charge,path,set(mandatory))

    def test_manifest_itself_is_b_and_mandatory_a_cannot_be_relabelled(self):
        a=self.root/'registrations/A-evidence.json';self.write(a,{'evidence':True})
        snapshot=self.snapshot()
        self.assertNotIn(str(self.root/'registrations/preparation.json'),snapshot['phase_a_files'])
        self.assertIn(str(a),snapshot['protected_phase_a_files'])
        with self.assertRaisesRegex(AssertionError,'mandatory A'):
            self.snapshot(self.prep([a]),[str(a)])

    def test_missing_known_b_source_is_rejected(self):
        prep=self.prep();prep['phase_b_files']=prep['phase_b_files'][1:]
        with self.assertRaisesRegex(AssertionError,'Known B'):self.snapshot(prep)

    def test_a_replacement_with_preserved_mtime_is_detected(self):
        a=self.root/'phase-a/frozen.json';self.write(a,{'data':'aaaa'})
        snapshot=self.snapshot();self.write(self.root/'baseline.json',snapshot)
        self.state['phase_b_storage_baseline']=self.bind(self.root/'baseline.json');self.write(self.root/'state.json',self.state)
        before=a.stat();a.write_text(a.read_text().replace('aaaa','bbbb'))
        os.utime(a,ns=(before.st_atime_ns,before.st_mtime_ns))
        with self.assertRaisesRegex(AssertionError,'Protected A evidence'):op.owned_usage('B')

    def test_a_hardlink_does_not_hide_b_alias(self):
        a=self.root/'phase-a/a.bin';a.write_bytes(b'x'*8192)
        b=self.root/'phase-b/b.bin';os.link(a,b)
        snapshot=self.snapshot()
        baseline=self.root/'baseline.json';self.write(baseline,snapshot)
        # Baseline output is B-owned; do not accidentally protect a fixture
        # control file which this fixture itself is about to replace.
        snapshot['phase_a_files'].pop(str(baseline),None);snapshot['protected_phase_a_files'].pop(str(baseline),None)
        snapshot['phase_a_files'].pop(str(self.root/'.metadata-budget.lock'),None)
        self.write(baseline,snapshot);self.state['phase_b_storage_baseline']=self.bind(baseline);self.write(self.root/'state.json',self.state)
        # Isolate the two aliases from ordinary B fixture metadata. Visiting
        # unchanged A first must still charge the exact B alias inode once.
        def aliases(path,pattern):
            return iter([a,b]) if path==self.root else iter([])
        with mock.patch.object(Path,'rglob',aliases):
            self.assertEqual(op.owned_usage('B'),a.stat().st_blocks*512)
        self.assertGreaterEqual(snapshot['phase_a_closed_owned_bytes'],a.stat().st_blocks*512)

    def test_timeout_recovery_and_settlement_share_hard_deadline(self):
        self.bundle();admit._enqueue(self.review,self.manifest)
        calls=[];recovery_observations=[];original=admit.write
        def checked_write(path,value):
            if Path(path).parent==self.root/'admission-holds':
                recovery_observations.append(list(calls))
            return original(path,value)
        with (mock.patch.object(admit,'validate_dependencies',side_effect=TimeoutError('Injected real replay timeout')),
             mock.patch.object(admit.signal,'signal',return_value=None),
             mock.patch.object(admit.signal,'alarm',side_effect=calls.append),
             mock.patch.object(admit,'write',side_effect=checked_write)):
            with self.assertRaisesRegex(RuntimeError,'Admission/replay did not complete'):
                admit.enqueue(self.review,self.manifest)
        self.assertEqual(calls,[360,60,0])
        self.assertEqual(recovery_observations,[[360,60]])
        holds=[common.read(p) for p in (self.root/'admission-holds').glob('writer-*.json')]
        self.assertEqual(holds[0]['status'],'review_required_replay_blocked')
        charge=common.read(next((self.root/'accounting').glob('B-admission-writer-*.json')))
        self.assertLess(charge['cpu_seconds'],425)


def main(destination):
    assert sys.dont_write_bytecode
    assert Path(destination).is_absolute() and Path(destination).is_relative_to(common.ROOT/'reports')
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(MetadataFixture)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    output=dict(status='passed' if result.wasSuccessful() else 'failed',tests_run=result.testsRun,
        failures=[{'test':str(test),'traceback':trace} for test,trace in [*result.failures,*result.errors]],
        source_bindings=SOURCE_BINDINGS+[common.bind(__file__)],completed_utc=common.now(),
        scope='Isolated stdlib metadata/filesystem fault fixtures. No live enqueue, controller, GPU, model, array or numerical path qualification.')
    durable_common.immutable(destination,output)
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':
    raise SystemExit(main(sys.argv[1]))
