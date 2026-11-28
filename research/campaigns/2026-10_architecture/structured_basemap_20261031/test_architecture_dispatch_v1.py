"""Unexecuted isolated stdlib dispatcher/ownership fault fixtures.

Use only the separately registered metadata-fixture launcher. No numerical
imports, service/process launch, GPU lease, source arrays or live queue access.
"""
from contextlib import ExitStack
from pathlib import Path
from unittest import mock
import json
import os
import tempfile
import unittest

from . import common,durable_common,architecture_dispatch_v1 as dispatch
from . import operations_b_v2 as op


SOURCE_BINDINGS=[common.bind(m.__file__) for m in (common,durable_common,dispatch,op,op.architecture)]


def spec(ident,*,gpu=False,memory=6.,workers=1,card=None):
    return dict(id=ident,gpu=gpu,memory_gib=memory,workers=workers,card_id=card or ident)


def caps(*specs):
    return {s['id']:dict(global_workers=4,global_host_gib=32.,card_host_gib=32.) for s in specs}


class DispatchFixtures(unittest.TestCase):
    def test_gpu_first_with_exact_full_envelope(self):
        gpu=spec('z-gpu',gpu=True,memory=14);cpu=[spec('a-cpu-'+str(i)) for i in range(4)]
        selected,held=dispatch.plan(cpu+[gpu],[],caps(gpu,*cpu))
        self.assertEqual([s['id'] for s in selected],[gpu['id']]+[s['id'] for s in cpu[:3]])
        self.assertEqual(set(held),{cpu[3]['id']})

    def test_ready_gpu_prevents_cpu_refill(self):
        active=[spec('live-'+str(i)) for i in range(4)];gpu=spec('gpu',gpu=True,memory=14);cpu=spec('cpu')
        limits=caps(*active,gpu,cpu)
        selected,held=dispatch.plan([cpu,gpu],active,limits);self.assertFalse(selected);self.assertEqual(len(held),2)
        selected,_=dispatch.plan([cpu,gpu],active[:3],limits);self.assertEqual([s['id'] for s in selected],['gpu'])

    def test_memory_drain_protects_gpu(self):
        active=[spec('live-'+str(i),memory=8) for i in range(3)];gpu=spec('gpu',gpu=True,memory=14);cpu=spec('cpu',memory=2)
        limits=caps(*active,gpu,cpu)
        self.assertFalse(dispatch.plan([cpu,gpu],active,limits)[0])
        selected,_=dispatch.plan([cpu,gpu],active[:2],limits);self.assertEqual([s['id'] for s in selected],['gpu','cpu'])

    def test_unpublished_children_count(self):
        gpu=spec('pending',gpu=True,memory=14);other=spec('other',gpu=True,memory=14);cpu=[spec('cpu-'+str(i)) for i in range(4)]
        occupied=dispatch.reservations([], [gpu]);selected,_=dispatch.plan([other,*cpu],occupied,caps(gpu,other,*cpu))
        self.assertEqual([s['id'] for s in selected],[s['id'] for s in cpu[:3]])

    def test_published_pending_count_once(self):
        item=spec('same');self.assertEqual(dispatch.reservations([item],[dict(item)]),[item])

    def test_conflicting_pending_identity_fails(self):
        with self.assertRaises(ValueError):dispatch.reservations([spec('same')],[spec('same',memory=7)])

    def test_card_memory_cap(self):
        a=spec('a',card='shared');b=spec('b',card='shared');c=spec('c',card='different');limits=caps(a,b,c)
        limits['a']['card_host_gib']=limits['b']['card_host_gib']=8
        selected,_=dispatch.plan([a,b,c],[],limits);self.assertEqual([s['id'] for s in selected],['a','c'])

    def test_ongoing_probe_caps_apply_to_new_production(self):
        active=spec('probe',memory=2);large=spec('large',memory=3);small=spec('small',memory=2);limits=caps(active,large,small)
        limits['probe'].update(global_workers=2,global_host_gib=4)
        selected,_=dispatch.plan([large,small],[active],limits);self.assertEqual([s['id'] for s in selected],['small'])

    def test_candidate_probe_caps_apply_to_existing_work(self):
        active=spec('active',memory=3);probe=spec('probe',memory=2);limits=caps(active,probe)
        limits['probe'].update(global_workers=2,global_host_gib=4)
        self.assertFalse(dispatch.plan([probe],[active],limits)[0])

    def test_existing_gpu_allows_cpu_work(self):
        active=spec('active',gpu=True,memory=14);next_gpu=spec('next',gpu=True,memory=26);cpu=spec('cpu',memory=6)
        selected,_=dispatch.plan([next_gpu,cpu],[active],caps(active,next_gpu,cpu));self.assertEqual([s['id'] for s in selected],['cpu'])

    def test_later_fitting_gpu_clears_virtual_reservation(self):
        active=spec('active',memory=10);first=spec('a-gpu',gpu=True,memory=26);second=spec('b-gpu',gpu=True,memory=8);cpu=spec('cpu',memory=6)
        selected,_=dispatch.plan([cpu,first,second],[active],caps(active,first,second,cpu));self.assertEqual([s['id'] for s in selected],['b-gpu','cpu'])

    def test_order_is_deterministic(self):
        a=spec('a');b=spec('b');gpu=spec('gpu',gpu=True,memory=14);limits=caps(a,b,gpu)
        self.assertEqual(dispatch.plan([a,gpu,b],[],limits),dispatch.plan([b,a,gpu],[],limits))

    def test_missing_caps_and_duplicate_ready_rejected(self):
        a=spec('a')
        with self.assertRaises(ValueError):dispatch.plan([a],[],{})
        with self.assertRaises(ValueError):dispatch.plan([a,a],[],caps(a))

    def test_invalid_reservation_rejected(self):
        for changes in ({'memory_gib':float('nan')},{'workers':True},{'gpu':1}):
            a=spec('a');a.update(changes)
            with self.assertRaises(ValueError):dispatch.plan([a],[],caps(a))


class IsolatedFixture(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        base=Path(os.environ['STRUCTURED_FIXTURE_TMPDIR']);assert base.is_absolute() and base==base.resolve()
        self.root=Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix='dispatch-',dir=base)))
        self.stack.enter_context(mock.patch.object(op,'ROOT',self.root))
        self.stack.enter_context(mock.patch.object(op,'process',return_value=dict(pid=12345,start_ticks=789)))
        for name in ('controller','run','coordinate','acquire_gpu','gpu_snapshot','stop_group'):
            self.stack.enter_context(mock.patch.object(op,name,side_effect=AssertionError('Forbidden external interface')))
        for name in ('kill','killpg'):self.stack.enter_context(mock.patch.object(os,name,side_effect=AssertionError('Forbidden process signal')))
        for name in ('Popen','run','check_output'):self.stack.enter_context(mock.patch.object(op.subprocess,name,side_effect=AssertionError('Forbidden process launch')))
        self.s=dict(id='B-synthetic',phase='B',card_id='synthetic',family_id='synthetic',bucket_id='reserve',cpu_seconds_bound=100.,gpu_seconds_bound=20.)
        self.folder=self.root/'jobs'/self.s['id'];self.folder.mkdir(parents=True)
        durable_common.write(self.folder/'spec.json',self.s)

    def state(self,pid=12345,ticks=789):
        value=dict(status='running',controller=dict(pid=pid,start_ticks=ticks),started_utc='2026-01-01T00:00:00+00:00')
        durable_common.write(self.folder/'state.json',value);return (self.folder/'state.json').read_bytes()

    def charges(self):return list((self.root/'accounting').glob('*.json'))


class SettlementFixtures(IsolatedFixture):
    def test_no_owned_state_charges_preflight_only(self):
        op.settle_setup_failure(self.s,'fixture');self.assertEqual(len(self.charges()),1)
        self.assertFalse((self.folder/'receipt.json').exists());self.assertEqual(json.loads(self.charges()[0].read_text())['gpu_stage_seconds'],0)

    def test_foreign_running_state_remains_byte_exact(self):
        old=self.state(pid=22222);op.settle_setup_failure(self.s,'duplicate')
        self.assertEqual((self.folder/'state.json').read_bytes(),old);self.assertFalse((self.folder/'receipt.json').exists());self.assertEqual(len(self.charges()),1)

    def test_reused_pid_remains_foreign(self):
        old=self.state(ticks=788);op.settle_setup_failure(self.s,'pid reuse')
        self.assertEqual((self.folder/'state.json').read_bytes(),old);self.assertFalse((self.folder/'receipt.json').exists())

    def test_owned_setup_failure_settles_full_bound_once(self):
        self.state();op.settle_setup_failure(self.s,'owned failure')
        receipt=(self.folder/'receipt.json').read_bytes();value=json.loads(receipt)
        self.assertEqual(value['charged_cpu_seconds'],100);self.assertEqual(value['gpu_stage_seconds'],20)
        self.assertEqual(value['status'],'failed_setup_requires_review');self.assertFalse(self.charges())
        op.settle_setup_failure(self.s,'second call');self.assertEqual((self.folder/'receipt.json').read_bytes(),receipt);self.assertFalse(self.charges())

    def test_prior_terminal_receipt_remains_byte_exact(self):
        old=self.state(pid=22222);durable_common.write(self.folder/'receipt.json',dict(status='complete',fixture=True))
        receipt=(self.folder/'receipt.json').read_bytes();op.settle_setup_failure(self.s,'duplicate')
        self.assertEqual((self.folder/'receipt.json').read_bytes(),receipt);self.assertEqual((self.folder/'state.json').read_bytes(),old);self.assertEqual(len(self.charges()),1)


class BindingFixtures(unittest.TestCase):
    def test_every_runtime_policy_is_required(self):
        sources=[common.bind(m.__file__) for m in (op,op.architecture,dispatch)]
        op.validate_runtime_sources(sources)
        for i in range(3):
            with self.assertRaises(AssertionError):op.validate_runtime_sources(sources[:i]+sources[i+1:])
            changed=[dict(v) for v in sources];changed[i]['sha256']='0'*64
            with self.assertRaises(AssertionError):op.validate_runtime_sources(changed)

    def test_controller_review_binds_all_runtime_policies(self):
        review=dict(controller_source=common.bind(op.__file__),resource_policy_source=common.bind(op.architecture.__file__),dispatch_source=common.bind(dispatch.__file__))
        op.validate_controller_sources(review)
        for key in review:
            changed=dict(review);changed[key]=dict(review[key],sha256='0'*64)
            with self.assertRaises(AssertionError):op.validate_controller_sources(changed)
            changed=dict(review);del changed[key]
            with self.assertRaises(KeyError):op.validate_controller_sources(changed)


class LaunchFixtures(IsolatedFixture):
    def setUp(self):
        super().setUp();self.s['gpu']=False
        item=self.root/'specs'/('queued-'+self.s['id']+'.json');durable_common.write(item,self.s)
        self.queue=self.root/'queue/cpu'/(self.s['id']+'.json');durable_common.write(self.queue,dict(spec=common.bind(item)))
        self.healthy=object();self.children={'healthy':self.healthy};self.pending={'healthy':dict(id='healthy')};self.failures={}

    def failed(self):
        self.assertFalse(op.launch_selected(self.s,self.children,self.pending,self.failures))
        self.assertIs(self.children['healthy'],self.healthy)
        self.assertNotIn(self.s['id'],self.children);self.assertNotIn(self.s['id'],self.pending)
        self.assertTrue(op.launch_is_held(self.s['id'],self.failures))
        op.persist_launch_holds(self.failures);self.assertFalse(self.failures)
        record=json.loads((self.root/'launch-holds'/(self.s['id']+'.json')).read_text())
        self.assertEqual(record['status'],'failed_launch_requires_review');self.assertFalse(record['supervisor_returned'])
        self.assertTrue(op.launch_is_held(self.s['id'],{}));self.assertFalse(op.launch_is_held('another',{}))
        self.assertFalse((self.folder/'receipt.json').exists());self.assertFalse(self.charges())

    def test_popen_failure_preserves_healthy_workers(self):
        with mock.patch.object(op.subprocess,'Popen',side_effect=OSError('synthetic fork failure')):self.failed()

    def test_directory_failure_is_a_launch_hold(self):
        with mock.patch.object(op,'mkdir_durable',side_effect=OSError('synthetic directory failure')):self.failed()

    def test_queue_read_failure_is_a_launch_hold(self):
        self.queue.write_text('{');self.failed()

    def test_changed_queue_identity_is_a_launch_hold(self):
        value=dict(self.s,workers=2);item=self.root/'specs/changed.json';durable_common.write(item,value)
        durable_common.write(self.queue,dict(spec=common.bind(item)));self.failed()

    def test_log_open_failure_is_a_launch_hold(self):
        original=Path.open
        def opened(path,*args,**kwargs):
            if path.name=='scheduler.log':raise OSError('synthetic log failure')
            return original(path,*args,**kwargs)
        with mock.patch.object(Path,'open',opened):self.failed()

    def test_hold_write_failure_suspends_all_new_launches(self):
        self.assertFalse(op.launch_selected(self.s,self.children,self.pending,self.failures))
        with mock.patch.object(op,'write',side_effect=OSError('synthetic storage failure')):op.persist_launch_holds(self.failures)
        self.assertTrue(op.launch_is_held('another',self.failures));self.assertIs(self.children['healthy'],self.healthy)
        op.persist_launch_holds(self.failures);self.assertFalse(self.failures)

    def test_success_keeps_unpublished_child_reservation(self):
        fake=mock.Mock(pid=98765)
        with mock.patch.object(op.subprocess,'Popen',return_value=fake) as launch:
            self.assertTrue(op.launch_selected(self.s,self.children,self.pending,self.failures))
        self.assertIs(self.children[self.s['id']],fake);self.assertEqual(self.pending[self.s['id']],self.s)
        self.assertIn('-B',launch.call_args.args[0]);self.assertFalse(self.failures)

    def test_log_close_failure_keeps_started_child_supervised(self):
        fake=mock.Mock(pid=98765);original=Path.open
        class BrokenClose:
            def __enter__(self):return self
            def __exit__(self,*args):raise OSError('synthetic close failure')
        def opened(path,*args,**kwargs):return BrokenClose() if path.name=='scheduler.log' else original(path,*args,**kwargs)
        with mock.patch.object(Path,'open',opened),mock.patch.object(op.subprocess,'Popen',return_value=fake):
            self.assertFalse(op.launch_selected(self.s,self.children,self.pending,self.failures))
        self.assertIs(self.children[self.s['id']],fake);self.assertEqual(self.pending[self.s['id']],self.s)
        self.assertTrue(self.failures[self.s['id']]['supervisor_returned']);self.assertIs(self.children['healthy'],self.healthy)


def run():
    suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(cls) for cls in (DispatchFixtures,SettlementFixtures,BindingFixtures,LaunchFixtures)])
    result=unittest.TestResult();suite.run(result)
    failures=[dict(test=str(test),traceback=trace) for test,trace in result.failures+result.errors]
    return dict(status='passed' if result.wasSuccessful() else 'failed',tests_run=result.testsRun,failures=failures,
                source_bindings=SOURCE_BINDINGS,scope='Isolated stdlib planning/ownership metadata only. No native arrays, actual service activation, GPU lease or task execution.')
