"""Fault-injection checks for the resource supervisor. No GPU or data access."""
import json
import subprocess
import os
import signal
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from . import operations_v2 as op


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='structured-supervisor-',dir='/data2/latent-basemap-research/structured-basemap-20261031/audits')
        self.root=Path(self.tmp.name)
        self.patches=[patch.object(op,'ROOT',self.root),patch.object(op,'DOCS',self.root/'docs'),
                      patch.object(op,'RUNTIME',self.root/'runtime'),patch.object(op,'COORD',self.root/'coord.json')]
        for p in self.patches:p.start()
        for d in ['queue/cpu','queue/gpu','specs','jobs','accounting','docs','runtime']: (self.root/d).mkdir(parents=True,exist_ok=True)
        op.write(self.root/'state.json',dict(numerical_started_utc=None,phase_a_wall_stop_utc=None,phase_a_complete=False,phase_b_numerical_authorized=False))
        op.write(self.root/'ledger.json',dict(budgets={p:dict(cpu_core_hours=180,gpu_stage_hours=16,physical_gib=9,retained_gib=6) for p in ['A','B']}))
        op.write(self.root/'coord.json',dict(current=[],pending=[],requests=[{'id':'preserve'}],responses=[]))
        self.source=self.root/'runtime/fixture.py';self.source.write_text('# fixed source\n')
        self.reg=self.root/'registration.json'
        op.write(self.reg,dict(qualification_tranche=dict(id='test',phase='A',ordinal=1,gpu_seconds_cap=360,cpu_seconds_cap=3600,
            wall_seconds_cap=1800,workers_cap=2,host_gib_cap=8,scratch_gib_cap=1,retained_receipts_mib_cap=64,owned_scratch_directories=[])))

    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.tmp.cleanup()

    def spec(self,name,gpu=False):
        output=self.root/(name+'.json')
        s=dict(id=name,phase='A',kind='qualification',workers=1,library_threads=1,tranche_id='test',gpu=gpu,seconds=2,
               memory_gib=1,device_gib=27 if gpu else 0,new_disk_gib=.001,retained_gib_bound=.001,
               cpu_seconds_bound=80,gpu_seconds_bound=40 if gpu else 0,registration=op.bind(self.reg),sources=[op.bind(self.source)],
               disk_paths=[str(output)],sample_seconds=.5,
               outputs=[str(output)],dependencies=[],argv=[op.PYTHON,'-c',f'from pathlib import Path; Path({str(output)!r}).write_text("{{}}")'])
        path=self.root/'specs'/(name+'.json');op.write(path,s)
        op.write(self.root/'queue'/('gpu' if gpu else 'cpu')/(name+'.json'),dict(spec=op.bind(path)))
        return path,s

    def test_receipt_after_lease_release_and_coord_preservation(self):
        path,s=self.spec('success',True);events=[]
        def fake_acquire(stack,spec):
            events.append('acquired');stack.callback(events.append,'released');return None,()
        with patch.object(op,'acquire_gpu',fake_acquire):self.assertEqual(op.run(path),0)
        r=op.read(self.root/'jobs/success/receipt.json')
        self.assertEqual(events,['acquired','released']);self.assertGreater(r['gpu_stage_seconds'],0)
        self.assertGreater(r['charged_cpu_seconds'],r['wall_seconds'])
        op.coordinate(s);first=op.read(op.COORD);op.coordinate(s);second=op.read(op.COORD)
        self.assertEqual(first['current'][0]['started'],second['current'][0]['started'])
        self.assertEqual(first['current'][0]['eta'],second['current'][0]['eta'])
        op.coordinate();self.assertEqual(op.read(op.COORD)['requests'],[{'id':'preserve'}])

    def test_setup_failure_is_fully_reserved_then_reconciled(self):
        path,s=self.spec('setupfail',True);events=[]
        def failure(stack,spec):
            stack.callback(events.append,'released');raise RuntimeError('injected after acquisition')
        with patch.object(op,'acquire_gpu',failure):
            with self.assertRaises(RuntimeError):op.run(path)
        state=self.root/'jobs/setupfail/state.json';r=op.read(state);r['controller']={'pid':-1,'start_ticks':-1};op.write(state,r)
        op.reconcile_orphans();receipt=op.read(state.parent/'receipt.json')
        self.assertEqual(receipt['gpu_stage_seconds'],s['gpu_seconds_bound']);self.assertEqual(events,['released'])

    def test_output_identity_failure_still_settles(self):
        path,s=self.spec('hashfail');original=op.bind
        def bad_bind(p):
            if str(p)==s['outputs'][0]:raise OSError('injected output read failure')
            return original(p)
        with patch.object(op,'bind',bad_bind):self.assertEqual(op.run(path),1)
        r=op.read(self.root/'jobs/hashfail/receipt.json');self.assertEqual(r['status'],'failed');self.assertGreater(r['charged_cpu_seconds'],0)

    def test_orphan_child_stopped_and_receipt_reconciliation_idempotent(self):
        path,s=self.spec('orphan');folder=self.root/'jobs/orphan';folder.mkdir();op.write(folder/'spec.json',s)
        p=subprocess.Popen([op.PYTHON,'-c','import time; time.sleep(60)'],start_new_session=True)
        try:
            op.write(folder/'state.json',dict(id=s['id'],phase='A',status='running',spec=s,started_utc=op.now(),controller={'pid':-1,'start_ticks':-1},child=op.process(p.pid)))
            op.reconcile_orphans();p.wait(timeout=5);r=op.read(folder/'receipt.json')
            self.assertEqual(r['charged_cpu_seconds'],s['cpu_seconds_bound'])
            before=op.sha(folder/'receipt.json');state=op.read(folder/'state.json');state['status']='running';op.write(folder/'state.json',state)
            op.reconcile_orphans();self.assertEqual(op.sha(folder/'receipt.json'),before)
        finally:
            if p.poll() is None:op.stop_group(p)

    def test_tampered_spec_and_oversized_first_probe_rejected(self):
        path,s=self.spec('tampered');s['seconds']=1801;s['cpu_seconds_bound']=1900;op.write(path,s)
        with self.assertRaises(AssertionError):op.run(path)
        with self.assertRaises(AssertionError):op.validate(s)

    def test_dead_leader_with_live_descendant_is_stopped(self):
        path,s=self.spec('deadleader');folder=self.root/'jobs/deadleader';folder.mkdir();op.write(folder/'spec.json',s)
        command='import subprocess,time; subprocess.Popen(['+repr(op.PYTHON)+',"-c","import time; time.sleep(60)"]); time.sleep(60)'
        p=subprocess.Popen([op.PYTHON,'-c',command],start_new_session=True)
        try:
            for _ in range(100):
                members=op.group_members(p.pid)
                if len(members)>=2:break
                time.sleep(.02)
            self.assertGreaterEqual(len(members),2);leader=op.process(p.pid)
            op.write(folder/'state.json',dict(id=s['id'],phase='A',status='running',spec=s,started_utc=op.now(),
                     controller={'pid':-1,'start_ticks':-1},child=leader,observed_group_members=members))
            p.kill();p.wait(timeout=5);self.assertTrue(op.owned_group_alive(op.read(folder/'state.json')))
            op.reconcile_orphans();self.assertFalse(op.group_members(p.pid))
            self.assertEqual(op.read(folder/'receipt.json')['charged_cpu_seconds'],s['cpu_seconds_bound'])
        finally:
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            p.wait()

    def test_materialized_disk_is_not_reserved_twice(self):
        data=self.root/'payload';data.write_bytes(b'a'*8192)
        state=dict(spec=dict(new_disk_gib=16384/op.GIB),disk_paths=[str(data)],initial_scope_bytes=0)
        self.assertEqual(op.remaining_disk(state),16384-op.scope_bytes([data]))
        data.write_bytes(b'a'*32768);self.assertEqual(op.remaining_disk(state),0)

    def test_parent_child_write_scopes_are_rejected(self):
        parent=self.root/'payload';child=parent/'checkpoint'
        for proposed,existing in [(parent,child),(child,parent),(child,child)]:
            with self.assertRaises(AssertionError):op.assert_disjoint_scopes([proposed],[dict(disk_paths=[str(existing)])])
        op.assert_disjoint_scopes([parent],[dict(disk_paths=[str(self.root/'other')])])
        (self.root/'link').symlink_to(self.root/'other')
        with self.assertRaises(AssertionError):op.canonical_scopes([self.root/'link'])

    def test_live_cpu_guard_includes_monitor_subprocesses(self):
        self.assertEqual(op.cpu_charge(10,2,3,7),31)

    def test_retirement_during_scan_is_tolerated(self):
        data=self.root/'retired';data.write_bytes(b'a'*8192)
        original=Path.lstat
        def retired(p,*args,**kwargs):
            if p==data:raise FileNotFoundError(str(p))
            return original(p,*args,**kwargs)
        with patch.object(Path,'lstat',retired):self.assertEqual(op.scope_bytes([data]),0)


if __name__=='__main__':unittest.main()
