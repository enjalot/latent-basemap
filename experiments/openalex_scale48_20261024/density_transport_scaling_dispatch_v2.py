"""JSON round-trip repair for the repeated shared R29 evaluation registration."""
from .common import *
from . import density_transport_scaling_evaluation as original
from .queue_phase_v11 import injected
from .stage_benchmarks import job
import tempfile
import sys

QUAL=ROOT/'reports/density-transport-scaling-dispatch-json-qualification-v2.json'
REG=ROOT/'registrations/density-transport-scaling-dispatch-json-admission-v2.json'
FAILED=['r29-scale-support2m-ref4m-evaluation','r29-scale-support4m-ref4m-evaluation']


def normalize(value):return json.loads(json.dumps(value,sort_keys=True,allow_nan=False))


def publish(path,value):
    # Only the repeated shared metadata record contains Python tuple pairs.
    # JSON represents them as arrays; compare against that serialized form.
    immutable(path,normalize(value) if Path(path)==original.REG else value)


def adapted():return injected(original.stage,immutable=publish)


def qualify():
    original.validate();captured=[]
    class Captured(Exception):pass
    def capture(path,value):
        assert Path(path)==original.REG;captured.append(value);raise Captured
    try:injected(original.stage,immutable=capture)(2,4000000)
    except Captured:pass
    assert len(captured)==1
    expected=captured[0];saved=read(original.REG)
    differences=[k for k in expected if expected[k]!=saved[k]]
    assert differences==['cases'] and isinstance(expected['cases'][0],tuple) and isinstance(saved['cases'][0],list)
    assert normalize(expected)==saved
    with tempfile.TemporaryDirectory(prefix='r29-json-registration-',dir=ROOT/'data') as temp:
        path=Path(temp)/'shared.json';immutable(path,expected)
        assert read(path)==saved
        try:immutable(path,expected)
        except AssertionError:pass
        else:raise AssertionError('The original serialization mismatch was not reproduced')
        identity=bind(path);immutable(path,normalize(expected));assert bind(path)==identity
        changed=dict(expected,gates=dict(expected['gates'],minimum_B15_paired_lower=123))
        try:immutable(path,normalize(changed))
        except AssertionError:pass
        else:raise AssertionError('A changed scientific field was accepted')
        changed=dict(expected,registered_utc='changed')
        try:immutable(path,normalize(changed))
        except AssertionError:pass
        else:raise AssertionError('A changed timestamp was accepted')
        assert bind(path)==identity
    assert adapted().__code__ is original.stage.__code__
    for identifier in FAILED:
        receipt=read(ROOT/'jobs'/identifier/'receipt.json');assert receipt['status']=='failed'
        support=2 if 'support2m' in identifier else 4
        assert not original.staged(support,4000000).exists()
        for arm in ['native',*original.ARMS]:assert not original.case(support,4000000,arm)['query_registration'].exists()
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),original=bind(original.__file__),
        original_qualification=bind(original.QUAL),existing_registration=bind(original.REG),
        sole_mismatch='cases: Python tuple pairs versus JSON array pairs; registered timestamp is identical.',
        exact_existing_registration_bytes_preserved=True,changed_gates_and_timestamp_rejected=True,
        real_persisted_json_failure_and_repeated_write_replayed=True,
        original_staging_code_object_and_all_numerical_commands_unchanged=True,
        failed_attempts_before_any_per_case_query_registration=True,completed_utc=now()))
    print('R29 JSON persistence repair qualified; only tuple/list equality differed.',flush=True)


def validate():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for k in ['original','original_qualification','existing_registration']:assert bind(q[k]['path'])==q[k]
    assert read(REG)['qualification']==bind(QUAL)


def stage(support,count):
    validate();adapted()(support,count)


def admit():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    immutable(REG,dict(status='admitted',source=bind(Path(__file__)),qualification=bind(QUAL),
        original_source=bind(original.__file__),existing_scientific_registration=bind(original.REG),
        correction='Normalize only the repeated shared registration to its JSON representation before immutable equality. No timestamp, threshold, input, output, parameter or scientific source binding changes.',
        failed_attempts=[bind(ROOT/'jobs'/identifier/'receipt.json') for identifier in FAILED],registered_utc=now()))
    for identifier in FAILED:
        item=read(ROOT/'queue'/(identifier+'.json'));spec=read(item['job']['path']);successor=identifier+'-dispatch-v2'
        argv=list(spec['argv']);assert argv[2]==MODULE+'.density_transport_scaling_evaluation';argv[2]=MODULE+'.density_transport_scaling_dispatch_v2'
        immutable(ROOT/'queue-cancelled'/(identifier+'.json'),dict(successor=successor,
            admission=bind(REG),reason='JSON tuple/list persistence mismatch before any per-case numerical dispatch; failed receipt retained.',cancelled_utc=now()))
        job(successor,argv,seconds=spec['seconds'],threads=spec['threads'],memory=spec['memory_gib'],
            disk=spec['disk_gib'],outputs=spec['expected_outputs'],dependencies=[*item['dependencies'],REG,QUAL],
            priority=item['priority'],env=spec['env'])
    print('Both failed metadata-only density dispatch stages have qualified successors.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
