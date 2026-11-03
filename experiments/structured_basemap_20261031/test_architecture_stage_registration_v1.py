"""UNEXECUTED stdlib construction/forgery fixtures using actual file hashes.

All approvals/admissions here are explicitly synthetic temporary records.
No live state, services, arrays, model, GPU, data or numerical gate is used.
"""
import copy
from contextlib import ExitStack
from importlib.abc import MetaPathFinder
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from . import common,durable_common,architecture_resources as resources
from . import architecture_stage_registration_v1 as join
from . import architecture_stage_context_v5 as probe_context
from . import architecture_stage_context_v6 as production_context

SOURCE_BINDINGS=[common.bind(module.__file__) for module in
    (common,durable_common,resources,join,probe_context,production_context)]


class ConstructionFixture(unittest.TestCase):
    def setUp(self):
        base=Path(os.environ['STRUCTURED_FIXTURE_TMPDIR'])
        self.temp=tempfile.TemporaryDirectory(prefix='acyclic-',dir=base)
        self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        self.stack.enter_context(mock.patch.object(resources,'ROOT',self.root))
        self.ident='B-synthetic-task';self.admission_id='B-synthetic-admission'
        self.card=self.put('registrations/card.json',dict(status='synthetic_only'))
        self.request_path=self.root/'registrations/request.json'
        self.request=dict(schema='structured-architecture-stage-v1',status='registered',phase='B',
            task_id=self.ident,kind='qualification',card_registration=self.card,
            execution_admission_id=self.admission_id,operation='synthetic_only')
        request_binding=self.put('registrations/request.json',self.request)
        # Deliberately independent literal field rule, not join.CIRCULAR_SPEC_FIELDS.
        self.body=dict(id=self.ident,phase='B',kind='qualification',admission_id=self.admission_id,
            card_id='B-synthetic-card',card_registration=self.card,stage_request=request_binding,
            sources=[self.card,request_binding],gpu=False,workers=1,seconds=1,outputs=[])
        self.registration=dict(phase='B',status='registered',admission_id=self.admission_id,
            card_registration=self.card,sources=copy.deepcopy(self.body['sources']),
            job_roster=[copy.deepcopy(self.body)])
        self.registration_binding=self.put('registrations/execution.json',self.registration)
        core=self.put('reviews/core.json',dict(status='passed',synthetic_only=True,
            unresolved_material_objections=[],registration=self.registration_binding))
        review_body=dict(self.body,registration=self.registration_binding,admission_review=core)
        self.review=dict(status='passed',synthetic_only=True,unresolved_material_objections=[],
            registration=self.registration_binding,card_registration=self.card,
            permitted_spec_bodies=[review_body])
        self.review_binding=self.put('reviews/execution.json',self.review)
        self.spec=dict(review_body,execution_review=self.review_binding)
        self.spec_binding=self.put('specs/task.json',self.spec)
        self.manifest=self.put('registrations/manifest.json',dict(phase='B',registration=self.registration_binding,
            specs=[self.spec_binding]))
        clock=self.put('card-clocks/B-synthetic-card.json',dict(synthetic_only=True,card_id='B-synthetic-card'))
        self.admission=dict(id=self.admission_id,phase='B',status='admitted_complete_reviewed_roster',
            synthetic_only=True,execution_review=self.review_binding,registration=self.registration_binding,
            specs=[self.spec_binding],card_clock=clock)
        self.put('admissions/'+self.admission_id+'.json',self.admission)
        self.queue=self.put('queue/cpu/'+self.ident+'.json',dict(spec=self.spec_binding,
            admission=common.bind(self.root/'admissions'/f'{self.admission_id}.json')))

    def put(self,relative,value):
        path=self.root/relative
        durable_common.write(path,value)
        return common.bind(path)

    def joined(self,spec=None,request=None):
        spec=self.spec if spec is None else spec;request=self.request if request is None else request
        resources.review_allowlist(spec)
        resources.admitted_membership(spec,common.checked(self.spec_binding))
        return join.resolve_execution_registration(spec,request)

    def replace_request(self,value):
        binding=self.put('registrations/request.json',value)
        spec=copy.deepcopy(self.spec);spec['stage_request']=binding
        spec['sources']=[binding if b['path']==binding['path'] else b for b in spec['sources']]
        return spec

    def alternate_registration(self,value):
        spec=copy.deepcopy(self.spec)
        spec['registration']=self.put('registrations/alternate.json',value)
        return spec

    def test_topological_build_with_actual_hashes_and_authority_joins(self):
        self.assertEqual(self.joined(),self.registration)
        manifest=common.read(common.checked(self.manifest))
        self.assertEqual(common.read(common.checked(manifest['specs'][0])),self.spec)
        self.assertNotIn('execution_registration',self.request)
        self.assertEqual({k:v for k,v in self.spec.items() if k not in
            {'registration','admission_review','execution_review'}},self.registration['job_roster'][0])
        for binding in self.spec['sources']+[self.spec['registration'],self.spec['admission_review'],self.review_binding,self.queue]:
            common.checked(binding)

    def test_request_raw_byte_substitution_rejected(self):
        changed=dict(self.request,operation='changed')
        self.put('registrations/request.json',changed)
        with self.assertRaises(AssertionError):join.resolve_execution_registration(self.spec,changed)

    def test_request_refreshed_hash_substitution_rejected(self):
        changed=dict(self.request,operation='changed');spec=self.replace_request(changed)
        with self.assertRaises(AssertionError):resources.review_allowlist(spec)
        with self.assertRaises(ValueError):join.resolve_execution_registration(spec,changed)

    def test_unbound_request_dictionary_rejected(self):
        with self.assertRaises(ValueError):join.resolve_execution_registration(self.spec,dict(self.request,operation='changed'))

    def test_same_id_alternate_registration_is_not_authority(self):
        spec=self.alternate_registration(dict(self.registration,extra='same-ID alternative'))
        # The structural join alone can be consistent. Exact independent review
        # and complete admission are the authority, not the admission string.
        self.assertEqual(join.resolve_execution_registration(spec,self.request)['extra'],'same-ID alternative')
        with self.assertRaises(AssertionError):resources.review_allowlist(spec)
        with self.assertRaises(AssertionError):resources.admitted_membership(spec,common.checked(self.spec_binding))

    def test_wrong_admission_identity_at_request_layer(self):
        for ident in ('B-wrong','A-wrong','B-bad/path',None,True,'B-'+'x'*121):
            changed=dict(self.request,execution_admission_id=ident);spec=self.replace_request(changed)
            with self.subTest(ident=ident),self.assertRaises(ValueError):join.resolve_execution_registration(spec,changed)

    def test_wrong_admission_identity_at_spec_layer(self):
        spec=dict(self.spec,admission_id='B-wrong')
        with self.assertRaises(ValueError):join.resolve_execution_registration(spec,self.request)
        with self.assertRaises(AssertionError):resources.review_allowlist(spec)

    def test_wrong_identity_at_registration_layer(self):
        for field,value in [('admission_id','B-wrong'),('phase','A'),('status','proposed'),('card_registration',{})]:
            spec=self.alternate_registration(dict(self.registration,**{field:value}))
            with self.subTest(field=field),self.assertRaises(ValueError):join.resolve_execution_registration(spec,self.request)

    def test_wrong_task_identity_in_request(self):
        for field,value in [('task_id','B-wrong'),('phase','A'),('kind','production'),('status','proposed'),('card_registration',{})]:
            changed=dict(self.request,**{field:value});spec=self.replace_request(changed)
            with self.subTest(field=field),self.assertRaises(ValueError):join.resolve_execution_registration(spec,changed)

    def test_request_absent_from_sources_rejected(self):
        spec=copy.deepcopy(self.spec);spec['sources']=[self.card]
        registration=dict(self.registration,sources=[self.card],job_roster=[{
            k:v for k,v in spec.items() if k not in {'registration','admission_review','execution_review'}}])
        spec['registration']=self.put('registrations/alternate.json',registration)
        with self.assertRaises(ValueError):join.resolve_execution_registration(spec,self.request)

    def test_altered_or_duplicated_job_roster_rejected(self):
        for roster in ([],[dict(self.body,seconds=2)],[self.body,self.body],[dict(self.body,id='B-wrong')]):
            spec=self.alternate_registration(dict(self.registration,job_roster=roster))
            with self.subTest(roster=roster),self.assertRaises(ValueError):join.resolve_execution_registration(spec,self.request)

    def test_legacy_reverse_hash_rejected(self):
        changed=dict(self.request,execution_registration=self.registration_binding);spec=self.replace_request(changed)
        with self.assertRaisesRegex(ValueError,'Circular'):join.resolve_execution_registration(spec,changed)

    def test_registration_later_byte_mutation_rejected(self):
        self.joined()
        witness=dict(request=self.spec['stage_request'],execution_registration=self.registration_binding,
            execution_admission_id=self.admission_id,inputs={},data_inputs={})
        for context in (probe_context,production_context):context.recheck_inputs(witness)
        self.put('registrations/execution.json',dict(self.registration,changed_after_authorization=True))
        with self.assertRaises(AssertionError):join.resolve_execution_registration(self.spec,self.request)
        for context in (probe_context,production_context):
            with self.subTest(context=context.__name__),self.assertRaises(AssertionError):context.recheck_inputs(witness)

    def test_witness_admission_identity_rejected(self):
        witness=dict(request=self.spec['stage_request'],execution_registration=self.registration_binding,
            execution_admission_id='B-wrong',inputs={},data_inputs={})
        for context in (probe_context,production_context):
            with self.subTest(context=context.__name__),self.assertRaises(RuntimeError):context.recheck_inputs(witness)

    def test_execution_review_byte_or_body_mutation_rejected(self):
        spec=dict(self.spec,seconds=2)
        with self.assertRaises(AssertionError):resources.review_allowlist(spec)
        self.put('reviews/execution.json',dict(self.review,changed=True))
        with self.assertRaises(AssertionError):resources.review_allowlist(self.spec)

    def test_admission_registration_spec_and_clock_substitution_rejected(self):
        clock=self.put('card-clocks/other.json',dict(synthetic_only=True))
        for field,value in [('registration',self.card),('execution_review',self.card),('specs',[]),('card_clock',clock),('status','pending')]:
            self.put('admissions/'+self.admission_id+'.json',dict(self.admission,**{field:value}))
            with self.subTest(field=field),self.assertRaises(AssertionError):resources.admitted_membership(self.spec,common.checked(self.spec_binding))


def main(destination):
    forbidden={'torch','numpy','scipy','sklearn','numba'}
    if sys.flags.optimize or not sys.dont_write_bytecode:raise RuntimeError('Ordinary nonoptimized python -B required')
    if any(name.split('.')[0] in forbidden for name in sys.modules):raise RuntimeError('Numerical import before fixtures')
    destination=Path(destination)
    if not destination.is_absolute() or not destination.is_relative_to(common.ROOT/'reports'):raise ValueError('Registered report required')
    attempts=[]
    class BlockNumerics(MetaPathFinder):
        def find_spec(self,fullname,path=None,target=None):
            if fullname.split('.')[0] in forbidden:
                attempts.append(fullname);raise RuntimeError('Numerical imports forbidden: '+fullname)
            return None
    with mock.patch.object(sys,'meta_path',[BlockNumerics(),*sys.meta_path]):
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ConstructionFixture))
    if attempts or any(name.split('.')[0] in forbidden for name in sys.modules):raise RuntimeError('Numerical import during fixtures')
    durable_common.immutable(destination,dict(status='passed' if result.wasSuccessful() else 'failed',tests_run=result.testsRun,
        failures=[dict(test=str(test),traceback=trace) for test,trace in result.failures+result.errors],
        source_bindings=SOURCE_BINDINGS+[common.bind(__file__)],completed_utc=common.now(),
        scope='Real SHA-bound temporary request/registration/spec/review/admission construction and forgery rejection only. Synthetic approvals do not authorize live work; no numerical validity, production stage or complete cost qualification.'))
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':raise SystemExit(main(sys.argv[1]))
