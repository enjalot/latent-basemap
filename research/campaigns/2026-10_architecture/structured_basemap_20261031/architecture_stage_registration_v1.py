"""Metadata-only acyclic stage request/registration join; no admission grant.

The registration authenticates the request through sources and job_roster.
A request refers back by admission identity, never by registration hash.
The supervised caller independently verifies live membership and review.
"""
from .durable_common import checked,read


CIRCULAR_SPEC_FIELDS={'registration','admission_review','execution_review'}


def resolve_execution_registration(spec,request):
    if 'execution_registration' in request:
        raise ValueError('Circular request-to-registration hash binding is forbidden')
    if read(checked(spec['stage_request']))!=request:
        raise ValueError('Stage request bytes differ from authenticated specification')
    if (request.get('phase')!='B' or request.get('status')!='registered' or
        request.get('task_id')!=spec.get('id') or request.get('kind')!=spec.get('kind') or
        request.get('card_registration')!=spec.get('card_registration')):
        raise ValueError('Request identity differs from the authenticated task')
    admission=request.get('execution_admission_id')
    if (type(admission) is not str or not admission.startswith('B-') or
        '/' in admission or len(admission)>120 or admission!=spec.get('admission_id')):
        raise ValueError('Exact execution admission identity required')
    registration=read(checked(spec['registration']))
    if (registration.get('phase')!='B' or registration.get('status')!='registered' or
        registration.get('admission_id')!=admission or
        registration.get('card_registration')!=spec.get('card_registration')):
        raise ValueError('Reviewed execution registration identity differs')
    if registration.get('sources')!=spec.get('sources') or spec.get('stage_request') not in registration['sources']:
        raise ValueError('Execution registration does not authenticate exact request/source roster')
    body={k:v for k,v in spec.items() if k not in CIRCULAR_SPEC_FIELDS}
    candidates=[s for s in registration.get('job_roster',[]) if s.get('id')==spec.get('id')]
    if len(candidates)!=1 or candidates[0]!=body:
        raise ValueError('Execution registration does not authenticate exact task body')
    return registration
