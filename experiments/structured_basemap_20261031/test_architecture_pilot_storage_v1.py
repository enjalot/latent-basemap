"""UNEXECUTED isolated stdlib filesystem faults for disposable pilot storage.

Every writable/read fixture is below the registered temporary directory.
No numerical imports, corpus paths, production cleanup or actual admission.
"""
from contextlib import ExitStack
from pathlib import Path
from unittest import mock
import copy
import os
import sys
import tempfile
import unittest

from . import common,durable_common
from . import architecture_pilot_storage_v1 as storage

SOURCE_BINDINGS=[common.bind(module.__file__) for module in (common,durable_common,storage)]


class StorageFixture(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        base=Path(os.environ['STRUCTURED_FIXTURE_TMPDIR'])
        if not base.is_absolute() or base!=base.resolve():raise ValueError('Confined canonical fixture base required')
        self.temp=Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix='pilot-storage-',dir=base)))
        self.root=self.temp/'root';self.retained=self.root/'phase-b/retained';self.scratch=self.root/'phase-b/scratch'
        self.retained.mkdir(parents=True);self.request_path=self.root/'registrations/request.json'
        self.ident='B-synthetic-storage';self.names=['graph','code','never-created']
        self.request=dict(kind='qualification',task_id=self.ident,artifact_root=str(self.retained),
            scratch_root=str(self.scratch),disposable_scratch_components=self.names)
        durable_common.immutable(self.request_path,self.request);self.binding=common.bind(self.request_path)
        self.stack.enter_context(mock.patch.object(storage,'ROOT',self.root))
        self.original_checked=storage.checked
        def confined_checked(binding):
            path=Path(binding['path'])
            if not path.resolve().is_relative_to(self.temp):raise AssertionError('External fixture read')
            return self.original_checked(binding)
        self.stack.enter_context(mock.patch.object(storage,'checked',confined_checked))
        self.workspace=storage.PilotWorkspace(task_id=self.ident,request=self.binding,retained_root=self.retained,
            scratch_root=self.scratch,components=self.names)

    def component(self,name='graph'):
        path=self.workspace.create(name);(path/'a.bin').write_bytes(b'synthetic-a');return path

    def evidence(self,name='graph',**changes):
        path=self.retained/'evidence'/(name+'.json')
        value=dict(task_id=self.ident,request=self.binding,component=name,kind='qualification',
            pilot_disposable=True,writers_closed=True,production_reuse_authorized=False,status='complete')
        value.update(changes);durable_common.immutable(path,value);return common.bind(path)

    def test_success_binds_created_retirements_and_unused_names(self):
        path=self.component();(path/'nested').mkdir();(path/'nested/b.bin').write_bytes(b'synthetic-b')
        result=self.workspace.retire('graph',self.evidence());self.assertEqual(result['status'],'retired')
        self.assertFalse(path.exists());closed=self.workspace.close();self.assertFalse(self.scratch.exists())
        self.assertEqual(set(closed['retirements']),{'graph'});self.assertEqual(closed['never_created'],['code','never-created'])
        intent=common.read(common.checked(result['intent']));self.assertEqual(intent['inventory']['file_bytes'],22)

    def test_failed_pilot_preserves_cause_and_identity_before_disposal(self):
        self.component();evidence=self.evidence(status='failed',failure_or_limit={'type':'SyntheticFailure','last_committed':64,'attempted':65})
        result=self.workspace.retire('graph',evidence);self.workspace.close()
        self.assertEqual(common.read(common.checked(evidence))['failure_or_limit']['attempted'],65)
        self.assertEqual(common.read(common.checked(result['intent']))['evidence'],evidence)

    def test_invalid_evidence_never_removes_files(self):
        path=self.component();original=dict(task_id=self.ident,request=self.binding,component='graph',kind='qualification',
            pilot_disposable=True,writers_closed=True,production_reuse_authorized=False,status='complete')
        for index,change in enumerate([{'kind':'production'},{'writers_closed':False},{'production_reuse_authorized':True},
            {'pilot_disposable':False},{'status':'failed'},{'task_id':'B-other'}]):
            destination=self.retained/f'invalid-{index}.json';durable_common.immutable(destination,dict(original,**change))
            with self.subTest(change=change),self.assertRaises(ValueError):self.workspace.retire('graph',common.bind(destination))
            self.assertTrue((path/'a.bin').exists())

    def test_fifo_rejected_before_opening(self):
        path=self.component();os.mkfifo(path/'fifo')
        with mock.patch.object(storage.os,'open',side_effect=AssertionError('FIFO was opened')) as opened:
            with self.assertRaisesRegex(ValueError,'regular files'):storage.regular_record(path/'fifo',Path('fifo'))
            opened.assert_not_called()
        with self.assertRaises(ValueError):self.workspace.retire('graph',self.evidence())
        self.assertTrue((path/'a.bin').exists())

    def test_symlink_and_hardlink_preserve_external_file(self):
        path=self.component();external=self.temp/'external';external.write_bytes(b'preserve')
        alias=path/'alias';alias.symlink_to(external)
        with self.assertRaises(ValueError):storage.inventory(path)
        alias.unlink();os.link(external,alias)
        with self.assertRaises(ValueError):self.workspace.retire('graph',self.evidence())
        self.assertEqual(external.read_bytes(),b'preserve');self.assertTrue((path/'a.bin').exists())

    def test_traversal_error_fails_before_any_removal(self):
        path=self.component();evidence=self.evidence()
        def failed_walk(scope,*,followlinks,onerror):
            yield str(scope),[],['a.bin'];onerror(PermissionError('synthetic inaccessible child'))
        with mock.patch.object(storage.os,'walk',failed_walk):
            with self.assertRaises(PermissionError):self.workspace.retire('graph',evidence)
        self.assertTrue((path/'a.bin').exists());self.assertFalse((self.retained/'retirements/graph/intent.json').exists())

    def test_file_change_after_intent_fails_before_deletion(self):
        path=self.component();evidence=self.evidence();original=storage.immutable
        def changed_after_intent(destination,value):
            original(destination,value)
            if Path(destination).name=='intent.json':(path/'a.bin').write_bytes(b'changed-after-intent')
        with mock.patch.object(storage,'immutable',changed_after_intent):
            with self.assertRaisesRegex(RuntimeError,'inventory changed'):self.workspace.retire('graph',evidence)
        self.assertTrue((path/'a.bin').exists());self.assertTrue((self.retained/'retirements/graph/intent.json').exists())
        self.assertFalse((self.retained/'retirements/graph/complete.json').exists())

    def test_partial_unlink_failure_retains_intent_and_blocks_closure(self):
        path=self.component();(path/'b.bin').write_bytes(b'second');evidence=self.evidence();original=Path.unlink
        def fault(target,*args,**kwargs):
            if target==path/'b.bin':raise OSError('synthetic second unlink failure')
            return original(target,*args,**kwargs)
        with mock.patch.object(Path,'unlink',fault):
            with self.assertRaises(OSError):self.workspace.retire('graph',evidence)
        self.assertFalse((path/'a.bin').exists());self.assertTrue((path/'b.bin').exists())
        self.assertTrue((self.retained/'retirements/graph/intent.json').exists())
        with self.assertRaisesRegex(RuntimeError,'retirement receipt'):self.workspace.close()
        with self.assertRaises(FileExistsError):self.workspace.retire('graph',evidence)
        self.assertTrue((path/'b.bin').exists())

    def test_intent_write_failure_preserves_all_scratch(self):
        path=self.component();evidence=self.evidence();original=storage.immutable
        def fault(destination,value):
            if Path(destination).name=='intent.json':raise OSError('synthetic intent persistence failure')
            return original(destination,value)
        with mock.patch.object(storage,'immutable',fault):
            with self.assertRaises(OSError):self.workspace.retire('graph',evidence)
        self.assertEqual((path/'a.bin').read_bytes(),b'synthetic-a')
        self.assertFalse((self.retained/'retirements/graph/complete.json').exists())
        with self.assertRaisesRegex(RuntimeError,'retirement receipt'):self.workspace.close()

    def test_completion_write_failure_never_claims_closure(self):
        path=self.component();evidence=self.evidence();original=storage.immutable
        def fault(destination,value):
            if Path(destination).name=='complete.json':raise OSError('synthetic completion persistence failure')
            return original(destination,value)
        with mock.patch.object(storage,'immutable',fault):
            with self.assertRaises(OSError):self.workspace.retire('graph',evidence)
        self.assertFalse(path.exists());self.assertTrue((self.retained/'retirements/graph/intent.json').exists())
        self.assertFalse((self.retained/'retirements/graph/complete.json').exists())
        with self.assertRaisesRegex(RuntimeError,'retirement receipt'):self.workspace.close()
        with self.assertRaises((FileNotFoundError,FileExistsError,RuntimeError)):self.workspace.retire('graph',evidence)
        self.assertFalse((self.retained/'scratch-closure.json').exists())

    def test_retirement_ancestry_is_synced_before_unlink(self):
        path=self.component();evidence=self.evidence();synced=[];sync=durable_common.sync_directory;unlink=Path.unlink
        def observe(directory):synced.append(Path(directory));return sync(directory)
        def verify(target,*args,**kwargs):
            self.assertIn(self.retained,synced);self.assertIn(self.retained/'retirements',synced)
            self.assertIn(self.retained/'retirements/graph',synced)
            return unlink(target,*args,**kwargs)
        with mock.patch.object(durable_common,'sync_directory',observe),mock.patch.object(Path,'unlink',verify):
            self.workspace.retire('graph',evidence)

    def test_request_and_ownership_external_copies_cannot_mutate_owner(self):
        expected=copy.deepcopy(self.binding);self.binding['sha256']='0'*64
        copy_of_request=self.workspace.request;copy_of_request['path']='changed'
        copy_of_owner=self.workspace.ownership;copy_of_owner['sha256']='0'*64
        self.assertEqual(self.workspace.request,expected);self.workspace.create('graph')

    def test_changed_ownership_or_request_files_block_new_writes(self):
        ownership=self.retained/'scratch-ownership.json';original=ownership.read_bytes()
        ownership.write_bytes(original+b' ')
        with self.assertRaises(AssertionError):self.workspace.create('graph')
        ownership.write_bytes(original);self.request_path.write_bytes(self.request_path.read_bytes()+b' ')
        with self.assertRaises(AssertionError):self.workspace.create('code')
        self.assertFalse((self.scratch/'graph').exists());self.assertFalse((self.scratch/'code').exists())

    def test_replaced_scratch_root_cannot_claim_closure(self):
        for directory in (self.scratch,self.retained):
            backup=directory.with_name('original-'+directory.name);directory.rename(backup);directory.mkdir()
            with self.subTest(directory=directory),self.assertRaises((RuntimeError,FileNotFoundError)):
                self.workspace.close()
            directory.rmdir();backup.rename(directory)

    def test_replaced_component_cannot_be_retired(self):
        path=self.component();path.rename(path.with_name('original-graph'));path.mkdir();(path/'a.bin').write_bytes(b'synthetic-a')
        with self.assertRaisesRegex(RuntimeError,'component directory was replaced'):self.workspace.retire('graph',self.evidence())
        self.assertTrue((path/'a.bin').exists())

    def test_caller_deleted_component_is_not_retirement(self):
        path=self.component();(path/'a.bin').unlink();path.rmdir()
        with self.assertRaisesRegex(RuntimeError,'retirement receipt'):self.workspace.close()
        self.assertFalse((self.retained/'scratch-closure.json').exists())

    def test_finite_inventory_bound_precedes_deletion(self):
        path=self.component()
        for index in range(storage.MAX_FILES):(path/f'extra-{index}').write_bytes(b'x')
        with self.assertRaisesRegex(ValueError,'file bound'):self.workspace.retire('graph',self.evidence())
        self.assertEqual(len(list(path.iterdir())),storage.MAX_FILES+1)

    def test_component_ownership_and_retirement_are_single_attempt(self):
        with self.assertRaises(ValueError):self.workspace.create('../outside')
        self.component()
        with self.assertRaises(FileExistsError):self.workspace.create('graph')
        evidence=self.evidence();self.workspace.retire('graph',evidence)
        with self.assertRaises(ValueError):self.workspace.retire('graph',evidence)
        self.workspace.close()


def main(destination):
    forbidden={'torch','numpy','scipy','sklearn','numba'}
    if sys.flags.optimize or not sys.dont_write_bytecode:raise RuntimeError('Ordinary python -B required')
    if any(name.split('.')[0] in forbidden for name in sys.modules):raise RuntimeError('Numerical import before fixtures')
    destination=Path(destination)
    if not destination.is_absolute() or not destination.is_relative_to(common.ROOT/'reports'):raise ValueError('Registered report location required')
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(StorageFixture)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if any(name.split('.')[0] in forbidden for name in sys.modules):raise RuntimeError('Numerical import during fixtures')
    durable_common.immutable(destination,dict(status='passed' if result.wasSuccessful() else 'failed',tests_run=result.testsRun,
        failures=[dict(test=str(test),traceback=trace) for test,trace in result.failures+result.errors],
        source_bindings=SOURCE_BINDINGS+[common.bind(__file__)],completed_utc=common.now(),
        scope='Synthetic owned filesystem retirement and failure faults only; no real cleanup, numerical work, process admission or architecture activation.'))
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':raise SystemExit(main(sys.argv[1]))
